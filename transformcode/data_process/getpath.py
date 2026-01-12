import os
from extract_execution import ExtractExecution
import pickle
global_lang = os.environ.get("global_lang", "c")
print("global_lang", global_lang)


def extractCodePath(code, lang='c', method=None):

    if global_lang is not None:
        lang = global_lang
    print("extract", lang)
    extract = ExtractExecution(language=lang)
    t = extract.extractClassExecutionNew(code)
    # print(t)
    # print(''.join(t))
    # print(extract)
    if method is not None and hasattr(extract, method) and lang == 'java':
        token = getattr(extract, method)(code)
    else:
        token = extract(code)
    print(token)
    return ' '.join(token)

if __name__ == "__main__":
    directory = '.\data\devign_dataset'
    output_directory = '.\data\devign_dataset_pkl'

    # 确保输出目录存在
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        with open(filepath, 'r') as file:
            content = file.read()
            code = extractCodePath(content)
            print(code)
            print("------------------")

            # 将得到的token序列保存到pkl文件中
            output_path = os.path.join(output_directory, f"{filename}.pkl")
            with open(output_path, 'wb') as pkl_file:
                pickle.dump(code.split(), pkl_file)