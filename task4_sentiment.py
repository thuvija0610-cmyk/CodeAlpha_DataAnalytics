# ============================================================
# CODEALPHA INTERNSHIP — TASK 4: Sentiment Analysis
# Dataset: Sample Amazon product reviews (built-in)
# No external dataset download needed!
# ============================================================

# ---------- STEP 1: Install required libraries ----------
# Run in terminal first:
# pip install textblob nltk matplotlib seaborn pandas wordcloud

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import nltk
import re
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('vader_lexicon', quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords

sns.set_theme(style="whitegrid")
print("✅ All libraries loaded!")

# ============================================================
# STEP 2: Load Sample Amazon-Style Reviews Dataset
# ============================================================
reviews_data = {
    'review_text': [
        "This product is absolutely amazing! Best purchase I've ever made. Highly recommend!",
        "Terrible quality. Broke after 2 days. Complete waste of money. Very disappointed.",
        "It's okay, nothing special. Does the job but I expected better for the price.",
        "Fantastic! Exceeded all my expectations. Super fast delivery too!",
        "Worst product ever. Don't buy this. Total scam and useless.",
        "Pretty good overall. Minor issues but nothing major. Would buy again.",
        "Outstanding quality and great customer service. Five stars without hesitation!",
        "Not worth the money. Very average product with poor build quality.",
        "Absolutely love it! Works perfectly and looks great. Very happy customer.",
        "Disappointing. Arrived damaged and customer support was unhelpful.",
        "Decent product for the price. Not perfect but gets the job done.",
        "Incredible value! So much better than I expected. Will definitely order more.",
        "Poor quality control. Mine had defects right out of the box.",
        "Very satisfied with this purchase. Exactly as described and fast shipping.",
        "Mediocre at best. There are much better options available at this price.",
        "Love love love this product! Changed my life! Highly recommended to everyone.",
        "Do not buy! Completely useless and stopped working after a week.",
        "Good product, fast shipping. Happy with the purchase overall.",
        "Nothing special, but it works. Average in every way possible.",
        "Exceptional product and service! Will be ordering again for sure.",
        "Cheap and flimsy. Not as advertised. Returned immediately.",
        "Great quality for the price. Surprised by how good it actually is.",
        "Solid product. Does exactly what it promises. No complaints from me.",
        "Way overpriced for what you get. Completely underwhelmed.",
        "This is a game changer! So useful and high quality. Brilliant!",
        "Arrived late and was not as described. Very frustrating experience.",
        "Good enough. Serves its purpose. Nothing to write home about.",
        "Perfect! Exactly what I needed. Very easy to use and great quality!",
        "Below average. Expected much more based on the reviews I read.",
        "Excellent product! Durable, functional and great value for money."
    ],
    'product': ['Headphones']*6 + ['Laptop Stand']*6 + ['Phone Case']*6 + ['Keyboard']*6 + ['Mouse']*6,
    'rating': [5, 1, 3, 5, 1, 4, 5, 2, 5, 1, 3, 5, 2, 5, 2, 5, 1, 4, 3, 5,
               1, 4, 4, 2, 5, 2, 3, 5, 2, 5]
}

df = pd.DataFrame(reviews_data)
print(f"✅ Dataset created with {len(df)} reviews!")
print(f"   Products: {df['product'].unique()}")

# ============================================================
# STEP 3: Text Cleaning Function
# ============================================================
def clean_text(text):
    text = text.lower()                          # lowercase
    text = re.sub(r'[^a-z\s]', '', text)        # remove special chars
    text = re.sub(r'\s+', ' ', text).strip()    # remove extra spaces
    return text

df['cleaned_text'] = df['review_text'].apply(clean_text)
print("\n✅ Text cleaned!")
print("Example:")
print(f"  Original: {df['review_text'][0]}")
print(f"  Cleaned:  {df['cleaned_text'][0]}")

# ============================================================
# STEP 4: Sentiment Analysis using VADER (NLP Tool)
# ============================================================
sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    scores = sia.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        return 'Positive'
    elif compound <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

def get_compound_score(text):
    return sia.polarity_scores(text)['compound']

df['sentiment'] = df['review_text'].apply(get_sentiment)
df['compound_score'] = df['review_text'].apply(get_compound_score)

# Also get TextBlob polarity for comparison
df['textblob_polarity'] = df['review_text'].apply(lambda x: TextBlob(x).sentiment.polarity)

print("\n✅ Sentiment analysis complete!")

# ============================================================
# STEP 5: Display Results
# ============================================================
print("\n" + "=" * 60)
print("SENTIMENT RESULTS (Sample):")
print("=" * 60)
display_cols = ['review_text', 'sentiment', 'compound_score', 'rating']
print(df[display_cols].head(10).to_string(index=False))

print("\n" + "=" * 60)
print("SENTIMENT DISTRIBUTION:")
print("=" * 60)
sent_counts = df['sentiment'].value_counts()
for sentiment, count in sent_counts.items():
    pct = count / len(df) * 100
    print(f"  {sentiment}: {count} reviews ({pct:.1f}%)")

print("\n" + "=" * 60)
print("SENTIMENT BY PRODUCT:")
print("=" * 60)
print(df.groupby('product')['sentiment'].value_counts().unstack(fill_value=0))

# ============================================================
# STEP 6: Visualizations
# ============================================================

# --- Chart 1: Sentiment Distribution Pie Chart ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sent_counts = df['sentiment'].value_counts()
colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#f39c12'}
pie_colors = [colors[s] for s in sent_counts.index]

axes[0].pie(sent_counts.values, labels=sent_counts.index, autopct='%1.1f%%',
            colors=pie_colors, startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Overall Sentiment Distribution', fontsize=14, fontweight='bold')

# --- Chart 2: Sentiment Count Bar ---
bars = axes[1].bar(sent_counts.index, sent_counts.values,
                   color=pie_colors, edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, sent_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(val), ha='center', fontweight='bold', fontsize=13)
axes[1].set_title('Sentiment Count', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Number of Reviews')
axes[1].set_ylim(0, max(sent_counts.values) + 3)

plt.suptitle('Amazon Reviews — Sentiment Analysis', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('sentiment_chart1_distribution.png', bbox_inches='tight')
plt.show()
print("✅ Chart 1 saved: sentiment_chart1_distribution.png")

# --- Chart 3: Sentiment by Product ---
fig, ax = plt.subplots(figsize=(12, 5))
product_sentiment = df.groupby(['product', 'sentiment']).size().unstack(fill_value=0)
product_sentiment.plot(kind='bar', ax=ax,
                       color=[colors.get(c, 'gray') for c in product_sentiment.columns],
                       edgecolor='white', width=0.7, rot=15)
ax.set_title('Sentiment by Product Category', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Product', fontsize=12)
ax.set_ylabel('Number of Reviews', fontsize=12)
ax.legend(title='Sentiment', fontsize=10)
plt.tight_layout()
plt.savefig('sentiment_chart2_by_product.png', bbox_inches='tight')
plt.show()
print("✅ Chart 2 saved: sentiment_chart2_by_product.png")

# --- Chart 4: Compound Score Distribution ---
fig, ax = plt.subplots(figsize=(10, 5))
color_map = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#f39c12'}
for sentiment, group in df.groupby('sentiment'):
    ax.scatter(group.index, group['compound_score'],
               c=color_map[sentiment], label=sentiment, s=80, alpha=0.8, edgecolors='white')
ax.axhline(y=0.05, color='green', linestyle='--', alpha=0.5, label='Positive threshold')
ax.axhline(y=-0.05, color='red', linestyle='--', alpha=0.5, label='Negative threshold')
ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
ax.set_title('VADER Compound Sentiment Scores per Review', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Review Index', fontsize=12)
ax.set_ylabel('Compound Score (-1 to +1)', fontsize=12)
ax.legend(fontsize=10)
ax.set_ylim(-1.1, 1.1)
plt.tight_layout()
plt.savefig('sentiment_chart3_scores.png', bbox_inches='tight')
plt.show()
print("✅ Chart 3 saved: sentiment_chart3_scores.png")

# --- Chart 5: Rating vs Sentiment Heatmap ---
fig, ax = plt.subplots(figsize=(8, 5))
pivot = df.groupby(['rating', 'sentiment']).size().unstack(fill_value=0)
sns.heatmap(pivot, annot=True, fmt='d', cmap='YlOrRd', ax=ax,
            linewidths=0.5, cbar_kws={'label': 'Count'})
ax.set_title('Rating vs Sentiment Heatmap', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Sentiment', fontsize=12)
ax.set_ylabel('Star Rating', fontsize=12)
plt.tight_layout()
plt.savefig('sentiment_chart4_heatmap.png', bbox_inches='tight')
plt.show()
print("✅ Chart 4 saved: sentiment_chart4_heatmap.png")

# ============================================================
# STEP 7: Save Results to CSV
# ============================================================
df.to_csv('sentiment_results.csv', index=False)
print("\n✅ Results saved to: sentiment_results.csv")

# ============================================================
# STEP 8: Final Summary
# ============================================================
print("\n" + "=" * 60)
print("🎉 SENTIMENT ANALYSIS COMPLETE!")
print("=" * 60)
print(f"  Total reviews analyzed: {len(df)}")
print(f"  Positive reviews: {(df['sentiment']=='Positive').sum()} ({(df['sentiment']=='Positive').mean()*100:.1f}%)")
print(f"  Negative reviews: {(df['sentiment']=='Negative').sum()} ({(df['sentiment']=='Negative').mean()*100:.1f}%)")
print(f"  Neutral reviews:  {(df['sentiment']=='Neutral').sum()} ({(df['sentiment']=='Neutral').mean()*100:.1f}%)")
print(f"  Average compound score: {df['compound_score'].mean():.3f}")
print("\nKey Insights:")
best_product = df.groupby('product').apply(lambda x: (x['sentiment']=='Positive').mean()).idxmax()
worst_product = df.groupby('product').apply(lambda x: (x['sentiment']=='Negative').mean()).idxmax()
print(f"  🏆 Most positive product: {best_product}")
print(f"  ⚠️  Most negative product: {worst_product}")
print("=" * 60)
