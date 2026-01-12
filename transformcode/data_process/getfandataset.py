import pandas as pd
import json
from tqdm import tqdm

# 读取 CSV 文件
csv_file_path = r'D:\data\MSR_data_cleaned\MSR_data_cleaned.csv'  # 请修改为实际文件路径
json_file_path = r'D:\code\firstcode1\transformcode\data\big_vul.json'

# 读取 CSV 文件
df = pd.read_csv(csv_file_path)

# 提取所需的字段
data = []

# 使用 tqdm 显示进度条
for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
    entry = {
        "commit_id": row["commit_id"],  # 假设 CSV 中列名为 'commit_id'
        "score": row["Score"],  # 假设 CSV 中列名为 'Score'
        "code": row["func_after"],  # 假设 CSV 中列名为 'func_after'
        "target": row["vul"]  # 假设 CSV 中列名为 'vul'
    }
    data.append(entry)

# 保存数据到 JSON 文件
with open(json_file_path, 'w') as json_file:
    json.dump(data, json_file, indent=4)

print(f"数据已成功保存到 {json_file_path}")
