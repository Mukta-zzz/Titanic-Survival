import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("train.csv")

df = df.drop(['Name'], axis=1)
#print(df.describe())

#sns.heatmap(df.corr(numeric_only=True),cmap="YlGnBu")
#plt.show()
numeric_cols = df.select_dtypes(include=np.number).columns.drop(['Survived', 'PassengerId'])

for col in numeric_cols:
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x=col, hue='Survived', multiple='dodge', kde=False)
    plt.title(f'Histogram of {col} by Survived')
    plt.show()

categorical_cols = df.select_dtypes(exclude=np.number).columns

for col in categorical_cols:
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=col, hue='Survived')
    plt.title(f'Countplot of {col} by Survived')
    plt.show()