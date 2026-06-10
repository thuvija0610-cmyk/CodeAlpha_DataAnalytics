# ============================================================
# CODEALPHA INTERNSHIP — TASK 2: Exploratory Data Analysis
# Dataset: Titanic (auto-downloaded)
# Just run each section top to bottom!
# ============================================================

# ---------- STEP 1: Install & Import Libraries ----------
# Run this in your terminal first:
# pip install pandas numpy matplotlib seaborn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported successfully!")

# ---------- STEP 2: Load Dataset ----------
# We'll use the Titanic dataset (famous beginner dataset)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print("✅ Dataset loaded!")
print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")

# ---------- STEP 3: First Look at the Data ----------
print("=" * 50)
print("FIRST 5 ROWS:")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("DATASET INFO (column types):")
print("=" * 50)
print(df.info())

# ---------- STEP 4: Basic Statistics ----------
print("\n" + "=" * 50)
print("BASIC STATISTICS:")
print("=" * 50)
print(df.describe())

# ---------- STEP 5: Check Missing Values ----------
print("\n" + "=" * 50)
print("MISSING VALUES PER COLUMN:")
print("=" * 50)
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])

# ---------- STEP 6: Handle Missing Values ----------
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)  # Too many missing values
print("\n✅ Missing values handled!")

# ---------- STEP 7: Key Questions & Analysis ----------

# Q1: What was the survival rate?
print("\n" + "=" * 50)
print("SURVIVAL RATE:")
print("=" * 50)
survival_rate = df['Survived'].mean() * 100
print(f"Overall survival rate: {survival_rate:.1f}%")
print(df['Survived'].value_counts().rename({0: 'Did Not Survive', 1: 'Survived'}))

# Q2: Did gender affect survival?
print("\n" + "=" * 50)
print("SURVIVAL BY GENDER:")
print("=" * 50)
print(df.groupby('Sex')['Survived'].mean().apply(lambda x: f"{x*100:.1f}%"))

# Q3: Did passenger class affect survival?
print("\n" + "=" * 50)
print("SURVIVAL BY PASSENGER CLASS:")
print("=" * 50)
print(df.groupby('Pclass')['Survived'].mean().apply(lambda x: f"{x*100:.1f}%"))

# Q4: Age distribution
print("\n" + "=" * 50)
print("AGE STATISTICS:")
print("=" * 50)
print(f"Average age: {df['Age'].mean():.1f} years")
print(f"Youngest: {df['Age'].min()} | Oldest: {df['Age'].max()}")

# Q5: Correlation matrix
print("\n" + "=" * 50)
print("CORRELATIONS WITH SURVIVAL:")
print("=" * 50)
numeric_cols = df.select_dtypes(include=[np.number]).columns
print(df[numeric_cols].corr()['Survived'].sort_values(ascending=False))

print("\n✅ EDA Complete! Insights found successfully.")
print("=" * 50)
print("KEY FINDINGS:")
print(f"  • {survival_rate:.1f}% of passengers survived")
print(f"  • Women had a much higher survival rate than men")
print(f"  • 1st class passengers had the best survival rate")
print(f"  • Average age of passengers was ~{df['Age'].mean():.0f} years")
print("=" * 50)
