from comment_deletion import CommentDeletion as CommentDeletion
from permute_declaration import PermuteDeclaration
from permute_statement import PermuteStatement   # need to test
from swap_condition import SwapCondition
from var_renaming import VariableRenaming
from while_for_exchange import WhileForExchange
from add_dummy_statement import AddDummyStatement
from arithmetic_transform import ArithmeticTransform
import os

global_lang = os.environ.get("global_lang", "c")
print("global_lang", global_lang)
def normalizeCode(code, lang='java', delComment=True):
    if global_lang is not None:
        lang = global_lang
    code = code.replace('  ', '')
    if delComment:
        commentDeletion = CommentDeletion(language=lang)
        _, code = commentDeletion(code)
        rename = VariableRenaming(language=lang)
        _, code = rename(code)
    return code
def transformCode(
        code,
        transformChain=[PermuteDeclaration, SwapCondition, ArithmeticTransform,
                        WhileForExchange, AddDummyStatement, PermuteStatement],
        suffix='',
        lang="c"):
    if global_lang is not None:
        lang = global_lang
    code = normalizeCode(code, lang=lang)

    # transformChain = [PermuteStatement]
    for Transform in transformChain:
        trans = Transform(language=lang)
        _, code = trans(code, suffix=suffix)
        # print('----', trans.__class__.__name__)
        # print(code)
        # print('----')
    return code
def read_c_files(directory,output_directory):
    if not os.path.exists(directory):
        print(f"Directory {directory} does not exist.")
        return

    # 如果输出目录不存在，则创建它
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    # 遍历指定目录
    for filename in os.listdir(directory):
        if filename.endswith('.c'):
            filepath = os.path.join(directory, filename)
            new_filename = filename.replace('.c', 'change.c')
            output_filepath = os.path.join(output_directory, new_filename)
            try:
                with open(filepath, 'r') as file:
                    content = file.read()
                    print(f"Reading {filename}:")
                    content = transformCode(content)
                    # 将转换后的内容写入新文件
                    with open(output_filepath, 'w') as output_file:
                        output_file.write(content)
                    print(f"Content saved to {new_filename}")
            except Exception as e:
                print(f"Error reading {filename}: {e}")


from tqdm import tqdm
import json


# Function to process JSON file with C code in 'func' section, with progress bar
def process_json_file(input_json_path, output_json_path):
    try:
        # 加载 JSON 文件，显式指定 UTF-8 编码
        with open(input_json_path, 'r', encoding='utf-8', errors='ignore') as json_file:
            data = json.load(json_file)

        # 使用 tqdm 显示进度条
        for entry in tqdm(data, desc="Processing functions", unit="code"):
            if 'func' in entry:
                original_code = entry['func']
                try:
                    # 转换代码
                    transformed_code = transformCode(original_code)

                    # 更新 entry 的 code 字段
                    entry['func'] = transformed_code
                except Exception as e:
                    print(f"Error transforming code: {e}")
                    continue

        # 保存更新后的 JSON 数据到文件，显式指定 UTF-8 编码
        with open(output_json_path, 'w', encoding='utf-8') as output_file:
            json.dump(data, output_file, indent=4, ensure_ascii=False)

        print(f"\nTransformed content saved to {output_json_path}")

    except Exception as e:
        print(f"Error processing JSON file: {e}")



# Usage example
input_json_path = r'G:\CoGRVD\pythonProject\xindata\oneth\dataset_oneth.json' # Path to the input JSON file
output_json_path = r'G:\CoGRVD\pythonProject\xindata\oneth\oneth_conversion.json' # Path to the output JSON file
process_json_file(input_json_path, output_json_path)



