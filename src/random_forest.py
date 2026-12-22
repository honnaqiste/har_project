# best acc : 94.20%
from pathlib import Path
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = Path(__file__).resolve().parent / "../data/raw"


def load_data(data_dir, split):
    folder = Path(data_dir) / split

    x_file = folder / f"X_{split}.txt"
    y_file = folder / f"y_{split}.txt"

    X = pd.read_csv(
        x_file, sep=r"\s+", header=None
    ).to_numpy(dtype=float)

    y = pd.read_csv(
        y_file, sep=r"\s+", header=None
    ).to_numpy(dtype=int).ravel()

    return X, y


def main(data_dir=DATA_DIR):

    # 1. 读取数据
    X_train, y_train = load_data(data_dir, "train")
    X_test, y_test = load_data(data_dir, "test")

    # 2. 构建模型
    model = Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=300,        # 树的数量
            max_depth=30,          # 可调，防止过拟合
            min_samples_leaf=1,
            class_weight="balanced", # 类别不平衡时有用，可删
            n_jobs=-1,               # 并行
            random_state=142,
            max_features="log2"
        ))
    ])

    # 3. 训练模型
    model.fit(X_train, y_train)

    # 4. 模型预测
    y_train_pred = model.predict(X_train)
    y_pred = model.predict(X_test)

    # 5. 模型评估
    print(f"训练准确率: {accuracy_score(y_train, y_train_pred):.2%}")
    print(f"预测准确率: {accuracy_score(y_test, y_pred):.2%}")

    print("\nClassification report:")
    print(classification_report(
        y_test, y_pred, digits=4, zero_division=0
    ))

    print("Confusion matrix (labels:", model.classes_, "):")
    print(confusion_matrix(
        y_test, y_pred, labels=model.classes_
    ))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR)