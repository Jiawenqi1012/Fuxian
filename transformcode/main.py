
import os

# Set up HTTP Proxy (if required)
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7897'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7897'
import os
import json
import logging
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from transformers import RobertaTokenizer, RobertaConfig
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
from model import CodeEmbed
from collections import Counter

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s:INFO: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(r"/pythonProject/data/bupingheng/tenth/dataset_tenth.txt", mode='w')
    ]
)

# 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 加载数据
def load_json_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:  # 明确指定 UTF-8 编码
        data = json.load(f)
    return data


# 准备数据集
def prepare_dataset(data1, data2):
    samples = []
    data2_dict = {item["commit_id"]: item for item in data2}  # 将 data2 转换为字典，键为 commit_id，值为对应样本
    all_funcs = [item["func"] for item in data2]  # 用于随机抽取负样本

    for item1 in tqdm(data1, desc="Preparing Dataset"):
        # 正样本（label=1）
        if item1["commit_id"] in data2_dict:
            item2 = data2_dict[item1["commit_id"]]
            label = 1
            target = item1["target"]
            samples.append((item1["func"], item2["func"], label, target))

        # 负样本（label=0）
        while True:
            random_func = random.choice(all_funcs)
            if random_func != item1["func"]:  # 确保随机 func 不等于当前 func
                label = 0
                target = item1["target"]
                samples.append((item1["func"], random_func, label, target))
                break

    return samples
# def prepare_dataset(data1, data2):
#     samples = []
#     data2_dict = {item["hash"]: item for item in data2}  # 将 data2 转换为字典，键为 commit_id，值为对应样本
#     all_funcs = [item["code"] for item in data2]  # 用于随机抽取负样本
#
#     for item1 in tqdm(data1, desc="Preparing Dataset"):
#         # 正样本（label=1）
#         if item1["hash"] in data2_dict:
#             item2 = data2_dict[item1["hash"]]
#             label = 1
#             target = item1["target"]
#             samples.append((item1["code"], item2["code"], label, target))
#
#         # 负样本（label=0）
#         while True:
#             random_func = random.choice(all_funcs)
#             if random_func != item1["code"]:  # 确保随机 func 不等于当前 func
#                 label = 0
#                 target = item1["target"]
#                 samples.append((item1["code"], random_func, label, target))
#                 break
#
#     return samples
# def prepare_dataset(data1, data2):
#     samples = []
#     data2_dict = {item["id"]: item for item in data2}  # 将 data2 转换为字典，键为 commit_id，值为对应样本
#     all_funcs = [item["code"] for item in data2]  # 用于随机抽取负样本
#
#     for item1 in tqdm(data1, desc="Preparing Dataset"):
#         # 正样本（label=1）
#         if item1["id"] in data2_dict:
#             item2 = data2_dict[item1["id"]]
#             label = 1
#             target = item1["target"]
#             samples.append((item1["code"], item2["code"], label, target))
#
#         # 负样本（label=0）
#         while True:
#             random_func = random.choice(all_funcs)
#             if random_func != item1["code"]:  # 确保随机 func 不等于当前 func
#                 label = 0
#                 target = item1["target"]
#                 samples.append((item1["code"], random_func, label, target))
#                 break
#
#     return samples
# def prepare_dataset(data1, data2):
#     samples = []
#     data2_dict = {item["hash"]: item for item in data2}  # 将 data2 转换为字典，键为 commit_id，值为对应样本
#     all_funcs = [item["code"] for item in data2]  # 用于随机抽取负样本
#
#     for item1 in tqdm(data1, desc="Preparing Dataset"):
#         # 正样本（label=1）
#         if item1["hash"] in data2_dict:
#             item2 = data2_dict[item1["hash"]]
#             label = 1
#             target = item1["target"]
#             samples.append((item1["code"], item2["code"], label, target))
#
#         # 负样本（label=0）
#         while True:
#             random_func = random.choice(all_funcs)
#             if random_func != item1["code"]:  # 确保随机 func 不等于当前 func
#                 label = 0
#                 target = item1["target"]
#                 samples.append((item1["code"], random_func, label, target))
#                 break
#
#     return samples
def save_samples_to_json(samples, output_path):
    data_to_save = []
    for func1, func2, label, target in samples:
        data_to_save.append({
            "func1": func1,
            "func2": func2,
            "label": label,
            "target": target
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=4)

    logging.info(f"Samples saved to {output_path}")
# 数据集类
class VulDataset(Dataset):
    def __init__(self, data, tokenizer, max_len):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        func1, func2, label, target = self.data[idx]
        tokenized1 = self.tokenizer(func1, padding="max_length", max_length=self.max_len, truncation=True,
                                    return_tensors="pt")
        tokenized2 = self.tokenizer(func2, padding="max_length", max_length=self.max_len, truncation=True,
                                    return_tensors="pt")
        return (tokenized1['input_ids'].squeeze(0),
                tokenized1['attention_mask'].squeeze(0),
                tokenized2['input_ids'].squeeze(0),
                tokenized2['attention_mask'].squeeze(0),
                torch.tensor(label),
                torch.tensor(target))




# 计算类别权重
def compute_class_weights(samples):
    label_counts = Counter([sample[3] for sample in samples])
    class_weights = torch.tensor([1.0 / label_counts[0], 1.0 / label_counts[1]], dtype=torch.float).to(DEVICE)
    return class_weights

# 分类器训练
def train_classifier(model, train_loader, val_loader, test_loader, optimizer, criterion, device, epochs):
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        total_loss = 0
        all_labels, all_preds = [], []

        for batch in tqdm(train_loader, desc=f"Training Classifier Epoch {epoch + 1}"):
            input_ids1, attention_mask1, input_ids2, attention_mask2, _, targets = [x.to(device) for x in batch]

            optimizer.zero_grad()

            outputs1 = model.encoder_q(input_ids=input_ids1, attention_mask=attention_mask1)
            outputs2 = model.encoder_q(input_ids=input_ids2, attention_mask=attention_mask2)
            combined_outputs = torch.cat((outputs1, outputs2), dim=1)

            logits = model.classifier(combined_outputs)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_labels.extend(targets.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)

        logging.info(f"Epoch {epoch + 1} ---Training--- Loss: {total_loss / len(train_loader):.4f} "
                     f"Accuracy: {accuracy:.4f} Precision: {precision:.4f} Recall: {recall:.4f} F1: {f1:.4f}")

        # 验证阶段
        # logging.info(f"Epoch {epoch + 1} ---Validation Results---")
        # evaluate_model(model, val_loader, criterion, device, mode="Validation")

        # 测试阶段
        logging.info(f"Epoch {epoch + 1} ---Test Results---")
        evaluate_model(model, test_loader, criterion, device, mode="Test")

# 测试函数
# def evaluate_model(model, loader, criterion, device, mode="Test"):
#     model.eval()
#     total_loss = 0
#     all_labels, all_preds = [], []
#
#     with torch.no_grad():
#         for batch in tqdm(loader, desc=f"{mode} Progress"):
#             input_ids1, attention_mask1, input_ids2, attention_mask2, _, targets = [x.to(device) for x in batch]
#
#             outputs1 = model.encoder_q(input_ids=input_ids1, attention_mask=attention_mask1)
#             outputs2 = model.encoder_q(input_ids=input_ids2, attention_mask=attention_mask2)
#             combined_outputs = torch.cat((outputs1, outputs2), dim=1)
#
#             logits = model.classifier(combined_outputs)
#             loss = criterion(logits, targets)
#             total_loss += loss.item()
#
#             preds = torch.argmax(logits, dim=1)
#             all_labels.extend(targets.cpu().numpy())
#             all_preds.extend(preds.cpu().numpy())
#
#     accuracy = accuracy_score(all_labels, all_preds)
#     precision = precision_score(all_labels, all_preds, zero_division=0)
#     recall = recall_score(all_labels, all_preds, zero_division=0)
#     f1 = f1_score(all_labels, all_preds, zero_division=0)
#
#     logging.info(f"----{mode}---- Loss: {total_loss / len(loader):.4f} "
#                  f"Accuracy: {accuracy:.4f} Precision: {precision:.4f} Recall: {recall:.4f} F1: {f1:.4f}")

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import os
import seaborn as sns

def evaluate_model(model, loader, criterion, device, mode="Test", output_dir="output_images"):
    model.eval()
    total_loss = 0
    all_labels, all_preds, all_probs = [], [], []

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"{mode} Progress"):
            input_ids1, attention_mask1, input_ids2, attention_mask2, _, targets = [x.to(device) for x in batch]

            outputs1 = model.encoder_q(input_ids=input_ids1, attention_mask=attention_mask1)
            outputs2 = model.encoder_q(input_ids=input_ids2, attention_mask=attention_mask2)
            combined_outputs = torch.cat((outputs1, outputs2), dim=1)

            logits = model.classifier(combined_outputs)
            loss = criterion(logits, targets)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_labels.extend(targets.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())  # 保存正类的概率

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    logging.info(f"----{mode}---- Loss: {total_loss / len(loader):.4f} "
                 f"Accuracy: {accuracy:.4f} Precision: {precision:.4f} Recall: {recall:.4f} F1: {f1:.4f}")


# 提取编码向量并保存
import json
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import RobertaTokenizer, RobertaConfig
from model import CodeEmbed

def load_json_data(file_path):
    """ 从 JSON 文件中加载数据 """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data
def extract_embeddings(model, loader, device, output_file):
    """
    仅提取 label=1 的编码向量，并保存 id（从 0 开始，仅递增 label=1 的样本）、combined_outputs（嵌入向量）、target 和 commit_id。
    :param model: 训练好的模型
    :param loader: DataLoader 加载的数据
    :param device: 计算设备 (CPU/GPU)
    :param output_file: 输出的 JSON 文件路径
    """
    model.eval()
    embeddings = []
    valid_id = 1  # 仅递增 label=1 的样本 ID

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting Embeddings"):
            # 按照索引分别从批次中获取数据
            input_ids1, attention_mask1, input_ids2, attention_mask2, labels, targets, commit_ids = batch

            # 将每个张量移动到设备
            input_ids1 = input_ids1.to(device)
            attention_mask1 = attention_mask1.to(device)
            input_ids2 = input_ids2.to(device)
            attention_mask2 = attention_mask2.to(device)
            labels = labels.to(device)
            targets = targets.to(device)

            # 计算两个代码片段的嵌入向量
            outputs1 = model.encoder_q(input_ids=input_ids1, attention_mask=attention_mask1)
            outputs2 = model.encoder_q(input_ids=input_ids2, attention_mask=attention_mask2)

            # 合并向量
            combined_outputs = torch.cat((outputs1, outputs2), dim=1).cpu().numpy()

            # 仅存 label=1 的数据
            for i in range(len(labels)):
                if labels[i].cpu().item() == 1:  # 仅保留 label=1 的样本
                    embeddings.append({
                        "id": valid_id,  # 仅对 label=1 的样本递增 ID
                        "vector": combined_outputs[i].tolist(),
                        "target": int(targets[i].cpu().item()),
                        "commit_id": commit_ids[i]  # 保留 commit_id
                    })
                    valid_id += 1  # 仅当 label=1 时递增 ID

    # 以紧凑格式保存 JSON，减少换行
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(embeddings, f, ensure_ascii=False, separators=(',', ':'))

    print(f"Filtered embeddings (label=1) saved to {output_file}")

def generate_and_save_embeddings(model_path, samples_path, output_file, batch_size=64):
    """
    加载训练好的模型，并提取仅 label=1 的编码向量，保存到 JSON 文件。
    """
    # 加载已存在的 samples 文件
    samples = load_json_data(samples_path)

    # 提取代码文本和目标
    func1_texts = [item["func1"] for item in samples]
    func2_texts = [item["func2"] for item in samples]
    labels = [item["label"] for item in samples]  # 获取 label
    targets = [item["target"] for item in samples]
    commit_ids = [item["commit_id"] for item in samples]  # 获取 commit_id

    print(f"Loaded {len(func1_texts)} samples.")

    # 初始化 tokenizer
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

    # 生成 PyTorch Dataset
    class VulDataset(torch.utils.data.Dataset):
        def __init__(self, func1_texts, func2_texts, labels, targets, commit_ids, tokenizer, max_len):
            self.func1_texts = func1_texts
            self.func2_texts = func2_texts
            self.labels = labels
            self.targets = targets
            self.commit_ids = commit_ids  # 保存 commit_id
            self.tokenizer = tokenizer
            self.max_len = max_len

        def __len__(self):
            return len(self.func1_texts)

        def __getitem__(self, idx):
            tokenized1 = self.tokenizer(self.func1_texts[idx], padding="max_length", max_length=self.max_len,
                                        truncation=True, return_tensors="pt")
            tokenized2 = self.tokenizer(self.func2_texts[idx], padding="max_length", max_length=self.max_len,
                                        truncation=True, return_tensors="pt")

            return (tokenized1['input_ids'].squeeze(0),
                    tokenized1['attention_mask'].squeeze(0),
                    tokenized2['input_ids'].squeeze(0),
                    tokenized2['attention_mask'].squeeze(0),
                    torch.tensor(self.labels[idx]),  # 这里加入 labels
                    torch.tensor(self.targets[idx]),  # 这里加入 targets
                    self.commit_ids[idx])  # 返回 commit_id

    dataset = VulDataset(func1_texts, func2_texts, labels, targets, commit_ids, tokenizer, max_len=128)

    # 创建 DataLoader
    test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 加载模型
    config = RobertaConfig.from_pretrained("roberta-base")
    model = CodeEmbed(config).to(DEVICE)

    # 加载训练好的模型参数
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    # 提取并保存编码向量（仅 label=1）
    extract_embeddings(model, test_loader, DEVICE, output_file)

    logging.info(f"Filtered embeddings (label=1) successfully saved to {output_file}")





# 主函数
def main():
    set_seed(42)

    data_path1 = r"G:\CoGRVD\pythonProject\data\bupingheng\tenth\dataset_tenth_conversion.json"
    data_path2 = r"G:\CoGRVD\pythonProject\data\bupingheng\tenth\dataset_tenth_normalized.json"


    # 加载数据
    data1 = load_json_data(data_path1)
    data2 = load_json_data(data_path2)

    # 准备样本
    samples = prepare_dataset(data1, data2)

    # 保存samples到文件
    samples_output_path = r"G:\CoGRVD\pythonProject\data\bupingheng\tenth\dataset_tenth_combine.json"
    save_samples_to_json(samples, samples_output_path)

    # 加载模型和其他设置
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    dataset = VulDataset(samples, tokenizer, max_len=128)

    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

    logging.info(f"Dataset sizes: Train={train_size}, Validation={val_size}, Test={test_size}")

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)


    config = RobertaConfig.from_pretrained("roberta-base")
    model = CodeEmbed(config).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    class_weights = compute_class_weights(samples)
    classifier_criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    train_classifier(model, train_loader, val_loader, test_loader, optimizer, classifier_criterion, DEVICE, epochs=100)

    # 保存模型
    model_save_path = r"G:\CoGRVD\pythonProject\data\bupingheng\tenth\dataset_tenth.bin"
    torch.save(model.state_dict(), model_save_path)
    logging.info(f"Model saved to {model_save_path}")


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 修改后的 main 函数


if __name__ == "__main__":
    main()
    #设置路径
    # model_path = r"G:\CoGRVD\pythonProject\data\bupingheng\half\dataset_half.bin"
    # samples_path = r"G:\CoGRVD\pythonProject\data\bupingheng\half\dataset_half__combine_with_commit.json"
    # embeddings_output_path = r"G:\CoGRVD\pythonProject\data\bupingheng\half\dataset_fiftieth_embeddings.json"

    # 运行提取函数
    # generate_and_save_embeddings(model_path, samples_path, embeddings_output_path)

