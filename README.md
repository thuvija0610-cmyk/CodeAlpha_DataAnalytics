# CodeAlpha Data Analytics Internship
## Complete Project Guide — Tasks 2, 3 & 4

---

## 📁 Files in This Project

| File | Task | Description |
|------|------|-------------|
| `task2_eda.py` | Task 2 | Exploratory Data Analysis on Titanic dataset |
| `task3_visualization.py` | Task 3 | 8 professional charts & a dashboard |
| `task4_sentiment.py` | Task 4 | Sentiment Analysis on Amazon-style reviews |

---

## 🚀 How to Run (Step-by-Step)

### Step 1: Install All Required Libraries
Open your terminal (Command Prompt / PowerShell) and run:
```
pip install pandas numpy matplotlib seaborn textblob nltk wordcloud
```

### Step 2: Create Your Project Folder
```
mkdir CodeAlpha_DataAnalytics
cd CodeAlpha_DataAnalytics
```

### Step 3: Copy all .py files into that folder

### Step 4: Run Each Task
```
python task2_eda.py
python task3_visualization.py
python task4_sentiment.py
```

---

## 📊 What Each Task Does

### Task 2: Exploratory Data Analysis (EDA)
- Loads the Titanic dataset automatically from the internet
- Checks data shape, types, and missing values
- Fills in missing values intelligently
- Answers key questions: survival rate, gender impact, age distribution
- Shows correlation between all numeric features
- **Output:** Printed analysis in terminal

### Task 3: Data Visualization
- Uses the same Titanic dataset
- Creates 8 professional charts:
  1. Survival Count Bar Chart
  2. Survival Rate by Gender
  3. Survival Rate by Passenger Class
  4. Age Distribution Histogram
  5. Fare Distribution Box Plot
  6. Embarkation Port Pie Chart
  7. Correlation Heatmap
  8. Full Dashboard (all charts in one image)
- **Output:** 8 PNG image files saved in your folder

### Task 4: Sentiment Analysis
- Analyzes 30 Amazon-style product reviews
- Uses VADER (NLP tool) to classify as Positive / Negative / Neutral
- Creates 4 visualizations (pie chart, bar, scatter, heatmap)
- Saves results to a CSV file
- **Output:** 4 PNG charts + sentiment_results.csv

---

## 📤 How to Submit

### 1. GitHub Upload
1. Go to github.com → New Repository
2. Name it: `CodeAlpha_DataAnalytics`
3. Upload all your .py files and generated PNG files
4. Add this README.md as well

### 2. LinkedIn Post (Required!)
Post a video running the code and showing your charts.
Tag **@CodeAlpha** in your post.
Include your GitHub repository link.

### 3. WhatsApp Group
Submit via the form shared in your WhatsApp group.

---

## 🔑 Key Findings (for your LinkedIn post)

**Task 2 & 3 — Titanic EDA:**
- Only ~38% of passengers survived the Titanic disaster
- Women had a ~74% survival rate vs only ~19% for men
- 1st class passengers had a ~63% survival rate vs ~24% for 3rd class
- Average passenger age was around 29 years

**Task 4 — Sentiment Analysis:**
- Analyzed 30 Amazon product reviews across 5 categories
- VADER NLP library classified each review as Positive/Negative/Neutral
- Higher star ratings strongly correlated with positive sentiment scores

---

## 🛠 Technologies Used
- **Python 3** — Programming language
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **Matplotlib & Seaborn** — Data visualization
- **TextBlob & VADER (NLTK)** — Natural Language Processing
- **Dataset:** Titanic (public domain) + custom Amazon-style reviews

---

*Internship by CodeAlpha | Data Analytics Domain*
