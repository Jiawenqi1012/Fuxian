from aicmder.torch.transformer import TransformerEncoder, TransformerDecoder, Embeddings, PADDING_INDEX, \
    ATTEN_TYPE_SELF, _position_encoding_default, _position_encoding_absolute, DotProductAttention, ATTEN_TYPE_HYGRA
from aicmder.torch.transformer import ActivationFunction, ACTIVATION_FUNCTIONS
from transformers.models.roberta.modeling_roberta import RobertaEmbeddings
from aicmder.torch import Module
import torch
import torch.nn as nn
import numpy as np
import logging
import json
import torch.nn.functional as F
logger = logging.getLogger(__name__)


class Encoder(Module):
    def __init__(self,
                 config,
                 d_model=512,
                 num_layers=2,
                 heads=8,
                 dropout=0.2,
                 max_relative_positions=32,
                 d_ff=2048,
                 attn_type=ATTEN_TYPE_SELF,
                 position_encoding=_position_encoding_default,
                 activation_fn=ActivationFunction.log_softmax):
        super().__init__()
        self.save_hyperparameters()

        self.config.hidden_size = d_model
        self.embeddings = RobertaEmbeddings(self.config)

        self.transformer_encoder = TransformerEncoder(
            heads, d_model, dropout, max_relative_positions, d_ff, embeddings=None,
            num_layers=num_layers, attn_type=attn_type, check_device=False)

        prev_dim = d_model
        dim = d_model
        self.fc = nn.Sequential(nn.Linear(prev_dim, prev_dim, bias=False),
                                nn.BatchNorm1d(prev_dim),
                                nn.ReLU(inplace=True),
                                nn.Linear(prev_dim, prev_dim, bias=False),
                                nn.BatchNorm1d(prev_dim),
                                nn.ReLU(inplace=True),
                                nn.Linear(prev_dim, dim, bias=False),
                                nn.BatchNorm1d(dim, affine=False))
        pred_dim = 128
        self.predictor = nn.Sequential(nn.Linear(dim, pred_dim, bias=False),
                                       nn.BatchNorm1d(pred_dim),
                                       nn.ReLU(inplace=True),
                                       nn.Linear(pred_dim, dim))

    def forward(self, input_ids, token_type_ids=None, position_ids=None, inputs_embeds=None,
                past_key_values=None, output_attentions=False, labels=None, return_mean=True, attention_mask=None):
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            batch_size, seq_length = input_shape
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
            batch_size, seq_length = input_shape
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        device = input_ids.device if input_ids is not None else inputs_embeds.device

        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=device)

        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            past_key_values_length=past_key_values_length,
        )

        # Mask the embeddings if attention_mask is provided
        if attention_mask is not None:
            attention_mask_expanded = attention_mask.unsqueeze(-1).expand(-1, -1, embedding_output.size(-1))
            embedding_output = embedding_output * attention_mask_expanded

        if isinstance(self.transformer_encoder, nn.TransformerEncoder):
            out = self.transformer_encoder(embedding_output)
            vec = out.mean(dim=1)
        else:
            out = self.transformer_encoder(embedding_output, output_attentions=output_attentions)

            if hasattr(self, "idf_dict"):
                nb, size = input_ids.shape
                idf_weight = []
                for i in range(nb):
                    temp = []
                    for j in input_ids[i]:
                        temp.append(self.idf_dict.get(str(j.item()), 1.0))
                    idf_weight.append(temp)
                idf_weight = torch.Tensor(idf_weight).to(device)

                vec = torch.mul(out[0], idf_weight.unsqueeze(-1))
                vec = vec.mean(dim=1)
            else:
                vec = out[0]
                if attention_mask is not None:
                    attention_mask_expanded = attention_mask.unsqueeze(-1).expand(out[0].size()).float()
                    vec = vec * attention_mask_expanded
                if return_mean:
                    vec = vec.mean(dim=1)

        if hasattr(self, "fc") and return_mean:
            vec = self.predictor(self.fc(vec))

        if output_attentions:
            return vec, out[1]

        if labels is not None:
            shift_logits = vec[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            return vec, loss

        return vec


class CodeEmbed(Module):
    def __init__(self,
                 config,
                 d_model=64,
                 num_layers=1,
                 heads=4,
                 dropout=0.1,
                 label_size=2,  # 分类任务的类别数量
                 K=96000,
                 T=0.07):
        super().__init__()
        self.save_hyperparameters()

        # 编码器
        self.encoder_q = Encoder(config, d_model=d_model, num_layers=num_layers, heads=heads, dropout=dropout)
        self.encoder_k = Encoder(config, d_model=d_model, num_layers=num_layers, heads=heads, dropout=dropout)

        # 分类器：输入大小为 2 * d_model（拼接编码器输出），输出大小为 label_size（分类数量）
        self.classifier = nn.Linear(d_model * 2, label_size)

        # Momentum Contrastive Learning
        self.register_buffer("queue", F.normalize(torch.randn(d_model, K), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.K = K
        self.T = T



    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * 0.999 + param_q.data * (1.0 - 0.999)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0, "K must be divisible by batch_size"

        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    def encode(self, x1, x2=None, attention_mask1=None, attention_mask2=None):
        vec1 = self.encoder_q(x1, attention_mask=attention_mask1)
        vec2 = self.encoder_q(x2, attention_mask=attention_mask2) if x2 is not None else vec1
        tree = torch.cat((vec1, vec2), dim=1)
        logits = self.hidden2label(tree)
        return logits

    def forward(self, x1, x2=None, attention_mask1=None, attention_mask2=None):
        if not self.training:
            logits = self.encode(x1, x2, attention_mask1, attention_mask2)
            return logits, None, None

        if x2 is None:
            x2 = x1
            attention_mask2 = attention_mask1

        q = F.normalize(self.encoder_q(x1, attention_mask=attention_mask1), dim=1)
        k = F.normalize(self.encoder_k(x2, attention_mask=attention_mask2), dim=1)

        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = F.normalize(k, dim=1)

        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        logits_contrastive = torch.cat([l_pos, l_neg], dim=1) / self.T

        self._dequeue_and_enqueue(k)

        tree = torch.cat((q, k), dim=1)  # 拼接两个编码器的输出
        logits = self.classifier(tree)  # 分类 logits
        return logits, None, logits_contrastive
