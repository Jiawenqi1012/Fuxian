import json
from tqdm import tqdm
import os
from comment_deletion import CommentDeletion
from var_renaming import VariableRenaming

global_lang = os.environ.get("global_lang", "c")
print("global_lang", global_lang)

def normalizeCode(code, lang='java', delComment=True):
    if global_lang is not None:
        lang = global_lang
    code = code.replace('  ', '')  # 去除多余空格
    if delComment:
        try:
            commentDeletion = CommentDeletion(language=lang)
            _, code = commentDeletion(code)
            rename = VariableRenaming(language=lang)
            _, code = rename(code)
        except Exception as e:
            print(f"Error during normalization: {e}")
    return code

# 只对code进行normalizeCode处理的函数
def process_json_normalize(input_json_path, output_json_path):
    try:
        # 读取JSON内容，显式指定UTF-8编码
        with open(input_json_path, 'r', encoding='utf-8', errors='ignore') as json_file:
            data = json.load(json_file)

        # 进度条显示
        for entry in tqdm(data, desc="Normalizing functions", unit="func"):
            if 'func' in entry:
                original_code = entry['func']
                try:
                    # 仅进行normalizeCode处理
                    normalized_code = normalizeCode(original_code)
                    # 更新entry中的func字段为处理后的代码
                    entry['func'] = normalized_code
                except Exception as e:
                    print(f"Error normalizing entry: {e}")
                    continue

        # 将更新后的数据保存到输出文件
        with open(output_json_path, 'w', encoding='utf-8') as output_file:
            json.dump(data, output_file, indent=4, ensure_ascii=False)

        print(f"\nNormalized content saved to {output_json_path}")

    except Exception as e:
        print(f"Error processing JSON file: {e}")


# 使用示例
input_json_path = r'G:\CoGRVD\pythonProject\xindata\oneth\dataset_oneth.json' # Path to the input JSON file
output_json_path = r'G:\CoGRVD\pythonProject\xindata\oneth\oneth_normalized.json'   # 输出JSON文件路径
process_json_normalize(input_json_path, output_json_path)
