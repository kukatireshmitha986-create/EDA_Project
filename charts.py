import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Column names for UCI Heart Disease Dataset
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak',
    'slope', 'ca', 'thal', 'target'
]

# Load dataset and convert ? to NaN
df = pd.read_csv(
    "Data/heart.csv",
    names=columns,
    na_values='?'
)

# Fill missing values with median
df = df.fillna(df.median(numeric_only=True))

# Dataset Information
print("\n===== DATASET INFORMATION =====")
print("Shape:", df.shape)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== FIRST 5 ROWS =====")
print(df.head())

# ---------------- CHART 1 ----------------
plt.figure(figsize=(8, 5))
sns.histplot(df['age'], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()

# ---------------- CHART 2 ----------------
plt.figure(figsize=(8, 5))
sns.countplot(x='sex', data=df)
plt.title("Gender Distribution")
plt.show()

# ---------------- CHART 3 ----------------
plt.figure(figsize=(8, 5))
sns.countplot(x='target', data=df)
plt.title("Heart Disease Count")
plt.show()

# ---------------- CHART 4 ----------------
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ---------------- CHART 5 ----------------
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x='age',
    y='chol',
    hue='target',
    data=df
)
plt.title("Age vs Cholesterol")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY")