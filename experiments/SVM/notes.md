## 最优模型
#### 参数
手动调参。
```py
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
```
#### 准确率
训练准确率: 100.00%
预测准确率: 95.96%
#### 分类报告
Classification report:
              precision    recall  f1-score   support

           1     0.9574    0.9980    0.9773       496
           2     0.9638    0.9618    0.9628       471
           3     0.9925    0.9500    0.9708       420
           4     0.9498    0.8859    0.9168       491
           5     0.9041    0.9568    0.9297       532
           6     1.0000    1.0000    1.0000       537

    accuracy                         0.9596      2947
   macro avg     0.9613    0.9587    0.9596      2947
weighted avg     0.9603    0.9596    0.9595      2947
#### 混淆矩阵
Confusion matrix (labels: [1 2 3 4 5 6] ):
[[495   0   1   0   0   0]
 [ 16 453   2   0   0   0]
 [  6  15 399   0   0   0]
 [  0   2   0 435  54   0]
 [  0   0   0  23 509   0]
 [  0   0   0   0   0 537]]
#### 特征重要性
Top 20 features:
feature_id                feature_name  importance_mean  importance_std
    183   tBodyGyroJerk-entropy()-X         0.107644        0.001913
    105    tBodyAccJerk-entropy()-Z         0.070783        0.001444
    106  tBodyAccJerk-arCoeff()-X,1         0.057073        0.000675
    288        fBodyAcc-entropy()-X         0.044587        0.000727
    188 tBodyGyroJerk-arCoeff()-X,3         0.037024        0.000790
    247          tBodyGyroMag-iqr()         0.033596        0.000709
    184   tBodyGyroJerk-entropy()-Y         0.031257        0.001367
    187 tBodyGyroJerk-arCoeff()-X,2         0.030359        0.001404
    559        angle(X,gravityMean)         0.029407        0.000786
    262 tBodyGyroJerkMag-arCoeff()1         0.029081        0.001764
    27      tBodyAcc-arCoeff()-X,2         0.028781        0.001647
    455      fBodyGyro-skewness()-X         0.027231        0.001005
    114  tBodyAccJerk-arCoeff()-Z,1         0.027149        0.001351
    194 tBodyGyroJerk-arCoeff()-Z,1         0.025789        0.000653
    146     tBodyGyro-arCoeff()-X,1         0.024674        0.001281
    366        fBodyAccJerk-iqr()-Z         0.023504        0.001058
    135           tBodyGyro-min()-Z         0.022715        0.001470
    58      tGravityAcc-energy()-Y         0.021192        0.000474
    42        tGravityAcc-mean()-Y         0.020865        0.000659
    446       fBodyGyro-entropy()-X         0.020620        0.001133