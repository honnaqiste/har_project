## 最优模型
#### 参数
手动调参。
```py
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=3.5,
        solver="lbfgs",
        max_iter=1000
    ))
])
```
#### 准确率
训练准确率: 99.85%
预测准确率: 95.62%
#### 分类报告
Classification report:
              precision    recall  f1-score   support

           1     0.9444    0.9940    0.9686       496
           2     0.9489    0.9469    0.9479       471
           3     0.9874    0.9310    0.9583       420
           4     0.9666    0.8839    0.9234       491
           5     0.9054    0.9718    0.9374       532
           6     0.9963    1.0000    0.9981       537

    accuracy                         0.9562      2947
   macro avg     0.9582    0.9546    0.9556      2947
weighted avg     0.9574    0.9562    0.9561      2947
#### 混淆矩阵
Confusion matrix (labels: [1 2 3 4 5 6] ):
[[493   0   3   0   0   0]
 [ 23 446   2   0   0   0]
 [  6  22 391   0   1   0]
 [  0   2   0 434  53   2]
 [  0   0   0  15 517   0]
 [  0   0   0   0   0 537]]
#### 特征重要性
Top 20 features:
 feature_id                feature_name  importance_mean  importance_std
        183   tBodyGyroJerk-entropy()-X         0.108107        0.001613
        105    tBodyAccJerk-entropy()-Z         0.037677        0.002530
        446       fBodyGyro-entropy()-X         0.033243        0.001090
        184   tBodyGyroJerk-entropy()-Y         0.028292        0.001273
        188 tBodyGyroJerk-arCoeff()-X,3         0.025109        0.000561
        187 tBodyGyroJerk-arCoeff()-X,2         0.021409        0.001002
        106  tBodyAccJerk-arCoeff()-X,1         0.020375        0.001190
        247          tBodyGyroMag-iqr()         0.019750        0.000831
        447       fBodyGyro-entropy()-Y         0.015941        0.001065
        194 tBodyGyroJerk-arCoeff()-Z,1         0.014717        0.000389
         33      tBodyAcc-arCoeff()-Y,4         0.014499        0.000976
        455      fBodyGyro-skewness()-X         0.014418        0.000375
        288        fBodyAcc-entropy()-X         0.014091        0.000917
         42        tGravityAcc-mean()-Y         0.012595        0.000568
        244          tBodyGyroMag-min()         0.012051        0.001031
        112  tBodyAccJerk-arCoeff()-Y,3         0.011725        0.000706
         51         tGravityAcc-max()-Y         0.011398        0.000458
        122          tBodyGyro-mean()-Y         0.010909        0.000669
         54         tGravityAcc-min()-Y         0.010854        0.000338
        161      tBodyGyroJerk-mean()-X         0.010092        0.001396