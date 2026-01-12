import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.svm import SVC
from tqdm import tqdm


# ---------------------------
# 1. 加载 JSON
# ---------------------------
def load_json(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)


# ---------------------------
# 2. 合并并检查特征
# ---------------------------
def ensure_1d_array(arr, name, commit_id):
    arr = np.array(arr)

    if arr.ndim == 1:
        return arr

    # 如果是二维且第二维有意义，尝试 flatten
    if arr.ndim == 2:
        arr = arr.flatten()
        print(f"[WARN] {name} for commit {commit_id} is 2D, auto-flattened to 1D.")
        return arr

    raise ValueError(f"{name} for commit {commit_id} has invalid shape {arr.shape}. Must be 1D or 2D.")


def merge_data(file1, file2):
    data1 = load_json(file1)
    data2 = load_json(file2)

    data1_dict = {item["commit_id"]: item for item in data1}
    data2_dict = {item["commit_id"]: item for item in data2}

    merged_data = []
    feature_length = None

    for commit_id in tqdm(data1_dict.keys(), desc="Processing commits"):
        if commit_id not in data2_dict:
            continue

        item1 = data1_dict[commit_id]
        item2 = data2_dict[commit_id]

        # 确保 outputs 和 vector 都是 1D
        o = ensure_1d_array(item1["outputs"], "outputs", commit_id)
        v = ensure_1d_array(item2["vector"], "vector", commit_id)

        # 拼接
        features = np.concatenate([o, v], axis=0)

        # 保证所有样本的特征长度一致
        if feature_length is None:
            feature_length = len(features)
        else:
            if len(features) != feature_length:
                raise ValueError(
                    f"Feature length mismatch at commit {commit_id}: "
                    f"{len(features)} != {feature_length}"
                )

        # 标签必须是 int 或 0/1
        label = item1["labels"]
        if isinstance(label, list):
            if len(label) != 1:
                raise ValueError(f"Label for commit {commit_id} is not scalar: {label}")
            label = label[0]

        merged_data.append({"features": features, "label": int(label)})

    return merged_data


# ---------------------------
# 3. 主流程
# ---------------------------
file1 = r'G:\CoGRVD\pythonProject\xindata\token_graph\fiftieth\fiftieth_merged_data.json'
file2 = r'G:\CoGRVD\pythonProject\xindata\fiftieth\dataset_fiftieth_embeddings.json'

merged_data = merge_data(file1, file2)

df = pd.DataFrame(merged_data)

# 特征与标签
X = np.vstack(df["features"].to_numpy())
y = df["label"].to_numpy()

# ---------------------------
# 4. 标准化 + 划分数据
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. SVM
# ---------------------------
svm = SVC(kernel="rbf", C=1, gamma="scale", random_state=42)
svm.fit(X_train, y_train)

y_pred = svm.predict(X_test)

# ---------------------------
# 6. 评估
# ---------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
