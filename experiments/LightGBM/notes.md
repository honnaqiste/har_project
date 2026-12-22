## 最优模型
模型倾向于使用更多但更简单的决策树，同时加强正则化。
#### 参数
```py
model = Pipeline([
    ("classifier", LGBMClassifier(
        objective="multiclass",
        n_estimators=400,
        learning_rate=0.1,
        num_leaves=7,
        min_child_samples=40,
        colsample_bytree=0.6,
        reg_lambda=1,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    ))
])
```
#### 准确率
训练准确率: 100.00%
预测准确率: 95.35%
#### 分类报告
Classification report:
              precision    recall  f1-score   support

           1     0.9385    0.9839    0.9606       496
           2     0.9380    0.9321    0.9350       471
           3     0.9875    0.9405    0.9634       420
           4     0.9447    0.9043    0.9240       491
           5     0.9185    0.9530    0.9354       532
           6     1.0000    1.0000    1.0000       537

    accuracy                         0.9535      2947
   macro avg     0.9545    0.9523    0.9531      2947
weighted avg     0.9540    0.9535    0.9535      2947
#### 混淆矩阵
Confusion matrix (labels: [1 2 3 4 5 6] ):
[[488   8   0   0   0   0]
 [ 26 439   5   1   0   0]
 [  6  19 395   0   0   0]
 [  0   2   0 444  45   0]
 [  0   0   0  25 507   0]
 [  0   0   0   0   0 537]]