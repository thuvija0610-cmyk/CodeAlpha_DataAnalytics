# ============================================================
# CODEALPHA INTERNSHIP — TASK 3: Data Visualization
# Dataset: Titanic (same as Task 2)
# Produces 8 professional charts saved as PNG files!
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set a clean visual style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 11

print("✅ Libraries ready!")

# ---------- Load Dataset ----------
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
print("✅ Dataset loaded & cleaned!")

# ============================================================
# CHART 1: Survival Count (Bar Chart)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))
survival_counts = df['Survived'].value_counts().rename({0: 'Did Not Survive', 1: 'Survived'})
colors = ['#e74c3c', '#2ecc71']
bars = ax.bar(survival_counts.index, survival_counts.values, color=colors, edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, survival_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8, str(val), ha='center', fontweight='bold', fontsize=13)
ax.set_title('Titanic: Survival Count', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Number of Passengers', fontsize=12)
ax.set_ylim(0, max(survival_counts.values) + 80)
plt.tight_layout()
plt.savefig('chart1_survival_count.png', bbox_inches='tight')
plt.show()
print("✅ Chart 1 saved: chart1_survival_count.png")

# ============================================================
# CHART 2: Survival by Gender (Grouped Bar)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))
gender_survival = df.groupby('Sex')['Survived'].mean() * 100
colors = ['#3498db', '#e91e8c']
bars = ax.bar(gender_survival.index, gender_survival.values, color=colors, edgecolor='white', linewidth=1.5, width=0.4)
for bar, val in zip(bars, gender_survival.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%', ha='center', fontweight='bold', fontsize=13)
ax.set_title('Survival Rate by Gender', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Survival Rate (%)', fontsize=12)
ax.set_ylim(0, 100)
ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% line')
ax.legend()
plt.tight_layout()
plt.savefig('chart2_survival_by_gender.png', bbox_inches='tight')
plt.show()
print("✅ Chart 2 saved: chart2_survival_by_gender.png")

# ============================================================
# CHART 3: Survival by Passenger Class (Bar Chart)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))
class_survival = df.groupby('Pclass')['Survived'].mean() * 100
class_labels = ['1st Class', '2nd Class', '3rd Class']
colors = ['#f39c12', '#95a5a6', '#cd7f32']
bars = ax.bar(class_labels, class_survival.values, color=colors, edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, class_survival.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%', ha='center', fontweight='bold', fontsize=13)
ax.set_title('Survival Rate by Passenger Class', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Survival Rate (%)', fontsize=12)
ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig('chart3_survival_by_class.png', bbox_inches='tight')
plt.show()
print("✅ Chart 3 saved: chart3_survival_by_class.png")

# ============================================================
# CHART 4: Age Distribution (Histogram)
# ============================================================
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(df[df['Survived']==0]['Age'], bins=30, alpha=0.7, color='#e74c3c', label='Did Not Survive', edgecolor='white')
ax.hist(df[df['Survived']==1]['Age'], bins=30, alpha=0.7, color='#2ecc71', label='Survived', edgecolor='white')
ax.axvline(df['Age'].mean(), color='navy', linestyle='--', linewidth=2, label=f'Mean Age: {df["Age"].mean():.1f}')
ax.set_title('Age Distribution by Survival', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Age (Years)', fontsize=12)
ax.set_ylabel('Number of Passengers', fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig('chart4_age_distribution.png', bbox_inches='tight')
plt.show()
print("✅ Chart 4 saved: chart4_age_distribution.png")

# ============================================================
# CHART 5: Fare Distribution by Class (Box Plot)
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
data_by_class = [df[df['Pclass']==1]['Fare'], df[df['Pclass']==2]['Fare'], df[df['Pclass']==3]['Fare']]
bp = ax.boxplot(data_by_class, patch_artist=True, labels=['1st Class', '2nd Class', '3rd Class'])
colors = ['#f39c12', '#95a5a6', '#cd7f32']
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('Fare Distribution by Passenger Class', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Fare (£)', fontsize=12)
plt.tight_layout()
plt.savefig('chart5_fare_boxplot.png', bbox_inches='tight')
plt.show()
print("✅ Chart 5 saved: chart5_fare_boxplot.png")

# ============================================================
# CHART 6: Embarkation Port (Pie Chart)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 6))
embark_counts = df['Embarked'].value_counts()
labels = {'S': 'Southampton (S)', 'C': 'Cherbourg (C)', 'Q': 'Queenstown (Q)'}
pie_labels = [labels.get(e, e) for e in embark_counts.index]
colors = ['#3498db', '#e74c3c', '#2ecc71']
wedges, texts, autotexts = ax.pie(embark_counts.values, labels=pie_labels, autopct='%1.1f%%',
                                   colors=colors, startangle=90, pctdistance=0.75,
                                   wedgeprops={'edgecolor': 'white', 'linewidth': 2})
for text in autotexts:
    text.set_fontweight('bold')
    text.set_fontsize(12)
ax.set_title('Passengers by Embarkation Port', fontsize=16, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('chart6_embarkation.png', bbox_inches='tight')
plt.show()
print("✅ Chart 6 saved: chart6_embarkation.png")

# ============================================================
# CHART 7: Heatmap — Correlation Matrix
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['PassengerId'])
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
            mask=mask, ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.8},
            annot_kws={'size': 11, 'weight': 'bold'})
ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('chart7_correlation_heatmap.png', bbox_inches='tight')
plt.show()
print("✅ Chart 7 saved: chart7_correlation_heatmap.png")

# ============================================================
# CHART 8: Dashboard — All Key Insights in One Figure
# ============================================================
fig = plt.figure(figsize=(16, 10))
fig.suptitle('Titanic Dataset — Data Analytics Dashboard', fontsize=20, fontweight='bold', y=1.01)

# Plot 1: Survival Count
ax1 = fig.add_subplot(2, 3, 1)
survival_counts = df['Survived'].value_counts().rename({0: 'No', 1: 'Yes'})
ax1.bar(survival_counts.index, survival_counts.values, color=['#e74c3c', '#2ecc71'], edgecolor='white')
ax1.set_title('Survival Count', fontweight='bold')
ax1.set_ylabel('Passengers')

# Plot 2: Survival by Gender
ax2 = fig.add_subplot(2, 3, 2)
gender_surv = df.groupby('Sex')['Survived'].mean() * 100
ax2.bar(gender_surv.index, gender_surv.values, color=['#3498db', '#e91e8c'], edgecolor='white')
ax2.set_title('Survival Rate by Gender', fontweight='bold')
ax2.set_ylabel('Survival %')
ax2.set_ylim(0, 100)

# Plot 3: Survival by Class
ax3 = fig.add_subplot(2, 3, 3)
class_surv = df.groupby('Pclass')['Survived'].mean() * 100
ax3.bar(['1st', '2nd', '3rd'], class_surv.values, color=['#f39c12', '#95a5a6', '#cd7f32'], edgecolor='white')
ax3.set_title('Survival Rate by Class', fontweight='bold')
ax3.set_ylabel('Survival %')
ax3.set_ylim(0, 100)

# Plot 4: Age Distribution
ax4 = fig.add_subplot(2, 3, 4)
ax4.hist(df['Age'], bins=25, color='#9b59b6', edgecolor='white', alpha=0.8)
ax4.axvline(df['Age'].mean(), color='red', linestyle='--', linewidth=2)
ax4.set_title('Age Distribution', fontweight='bold')
ax4.set_xlabel('Age')

# Plot 5: Embarkation Pie
ax5 = fig.add_subplot(2, 3, 5)
embark = df['Embarked'].value_counts()
ax5.pie(embark.values, labels=embark.index, autopct='%1.1f%%',
        colors=['#3498db', '#e74c3c', '#2ecc71'], startangle=90,
        wedgeprops={'edgecolor': 'white'})
ax5.set_title('Embarkation Ports', fontweight='bold')

# Plot 6: Survivors by Class + Gender (Stacked)
ax6 = fig.add_subplot(2, 3, 6)
pivot = df.groupby(['Pclass', 'Sex'])['Survived'].mean().unstack() * 100
pivot.plot(kind='bar', ax=ax6, color=['#3498db', '#e91e8c'], edgecolor='white', rot=0)
ax6.set_title('Survival % by Class & Gender', fontweight='bold')
ax6.set_ylabel('Survival %')
ax6.set_xlabel('Passenger Class')
ax6.legend(['Male', 'Female'], fontsize=9)
ax6.set_ylim(0, 110)

plt.tight_layout()
plt.savefig('chart8_dashboard.png', bbox_inches='tight', dpi=150)
plt.show()
print("✅ Chart 8 saved: chart8_dashboard.png")

print("\n" + "=" * 50)
print("🎉 ALL 8 CHARTS CREATED SUCCESSFULLY!")
print("=" * 50)
print("Files saved:")
for i in range(1, 9):
    names = ['survival_count', 'survival_by_gender', 'survival_by_class',
             'age_distribution', 'fare_boxplot', 'embarkation',
             'correlation_heatmap', 'dashboard']
    print(f"  📊 chart{i}_{names[i-1]}.png")
