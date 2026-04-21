import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
data_path = BASE_DIR / "data" / "Titanic.csv"

df = pd.read_csv(data_path)
print(df.head())
print(df.info()) # 看数据类型和缺失值
print(df.describe()) #看数值统计

df = df.copy()  # 可选：防止上游数据被污染
#处理缺失值
df['Age'] = df['Age'].fillna(df['Age'].median()) # 中位数填充
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0]) # 众数填充

#选特征，训练模型
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

features =['Pclass','Sex','Age','sibsp','Parch','Fare'] #选择特征
x = df[features]
y = df['Survived'] # 标签
# 划分训练集/验证集：80%训练，20%测试
x_train,x_val,y_train,y_val = train_test_split(x,y,test_size=0.2,random_state=42)
# 建立模型：随机森林模型
model = RandomForestClassifier(n_estimators=100,random_state=42) # 随机性每次都要一样
# 训练模型：开始学习规律：输入输出
model.fit(x_train,y_train)

y_pred = model.predict(x_val) # 预测：用验证集预测结果
print(f"Accuracy: {accuracy_score(y_val,y_pred):.4f}") # 评估模型：准确率


#分析结果
import numpy as np
#查看特征重要值
importances = model.feature_importances_
for feat,imp in sorted(zip(features,importances),key=lambda x: -x[1]):
    print(f"{feat}: {imp:.4f}")
#可视化
# 排序
indices = np.argsort(importances)[::-1]

# 画图
plt.figure()
plt.title("Feature Importance")
plt.bar(range(len(features)), importances[indices])
plt.xticks(range(len(features)), [features[i] for i in indices])
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

plt.savefig(output_dir / "feature_importance.png")
df.groupby('Sex')['Survived'].mean().plot(kind='bar')
plt.savefig(output_dir / "survival_by_sex.png")

if __name__ == "__main__":
    print("Training model...")
