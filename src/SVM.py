# best acc :
from pathlib import Path
import sys

import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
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
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            C=100.0,
            kernel="linear",
            gamma="scale",
            class_weight=None,
            probability=False,
            random_state=42,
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

    # 6. 特征重要性分析
    # 读取特征名称（features.txt 位于 data/ 下）
    features = pd.read_csv(
        Path(data_dir).parent / "features.txt",
        sep=r"\s+",
        header=None,
        names=["feature_id", "feature_name"]
    )

    print("\nCalculating permutation importance...")

    result = permutation_importance(
        model,
        X_train,
        y_train,
        scoring="accuracy",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    # 整理特征重要性
    features["importance_mean"] = result.importances_mean
    features["importance_std"] = result.importances_std

    features = features.sort_values(
        "importance_mean",
        ascending=False
    )

    # 输出前20个重要特征
    print("\nTop 20 features:")
    print(features.head(20).to_string(index=False))

    # 保存完整特征重要性结果
    output_dir = (
        Path(__file__).resolve().parent.parent
        / "experiments"
        / "SVM"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    features.to_csv(
        output_dir / "svm_feature_importance.csv",
        index=False
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR)