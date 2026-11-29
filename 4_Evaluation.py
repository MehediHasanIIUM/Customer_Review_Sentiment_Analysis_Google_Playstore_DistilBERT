import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns

# load data
df = pd.read_csv("/Users/USERNAME/Desktop/Duolingo_Gapp_reviews_sentiment.csv")

print("="*60)
print("EVALUATION OF SENTIMENT PREDICTIONS vs STAR RATINGS")
print("="*60)

# create ground truth from stars
def stars_to_sentiment(stars):
    if stars <= 2:
        return 'negative'
    elif stars == 3:
        return 'neutral'  # check if this exists in predictions
    else:  # 4-5 stars
        return 'positive'

df['true_sentiment'] = df['stars'].apply(stars_to_sentiment)

# check if neutral exists in predictions
if 'neutral' not in df['sentiment'].unique():
    # If no neutral in predictions, convert neutral to positive for comparison
    df.loc[df['true_sentiment'] == 'neutral', 'true_sentiment'] = 'positive'

# get unique classes
classes = sorted(set(df['true_sentiment'].unique()) | set(df['sentiment'].unique()))

print("\nDistribution:")
print("True sentiment from stars:")
print(df['true_sentiment'].value_counts())
print("\nPredicted sentiment:")
print(df['sentiment'].value_counts())

# calculate metrics
y_true = df['true_sentiment']
y_pred = df['sentiment']

print("\n" + "="*60)
print("CLASSIFICATION REPORT:")
print("="*60)
print(classification_report(y_true, y_pred, target_names=classes))

# confusion Matrix
cm = confusion_matrix(y_true, y_pred, labels=classes)
cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in classes], 
                    columns=[f"Pred_{c}" for c in classes])

print("\nCONFUSION MATRIX:")
print(cm_df)

# calculate overall metrics
accuracy = accuracy_score(y_true, y_pred)
precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro')
precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')

# calculate per-class metrics
precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=classes)

print("\n" + "="*60)
print("DETAILED METRICS:")
print("="*60)
print(f"{'Class':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
print("-" * 50)
for i, cls in enumerate(classes):
    print(f"{cls:<10} {precision[i]:<10.4f} {recall[i]:<10.4f} {f1[i]:<10.4f} {support[i]:<10}")

print("\n" + "="*60)
print("OVERALL METRICS:")
print("="*60)
print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {precision_macro:.4f}")
print(f"Macro Recall:       {recall_macro:.4f}")
print(f"Macro F1-Score:     {f1_macro:.4f}")
print(f"Weighted Precision: {precision_weighted:.4f}")
print(f"Weighted Recall:    {recall_weighted:.4f}")
print(f"Weighted F1-Score:  {f1_weighted:.4f}")

# confusion matrix heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=True)
plt.title('Confusion Matrix: Predicted vs True Sentiment (from Stars)', fontsize=14, pad=20)
plt.xlabel('Predicted Sentiment', fontsize=12)
plt.ylabel('True Sentiment (from Stars)', fontsize=12)
plt.tight_layout()
plt.show()

# metrics comparison
metrics_df = pd.DataFrame({
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1
}, index=classes)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
colors = ['red', 'green', 'blue'] if len(classes) == 3 else ['red', 'green']

for idx, metric in enumerate(['Precision', 'Recall', 'F1-Score']):
    axes[idx].bar(classes, metrics_df[metric], color=colors[:len(classes)])
    axes[idx].set_title(f'{metric} by Class', fontsize=12, fontweight='bold')
    axes[idx].set_ylim([0, 1])
    axes[idx].set_ylabel('Score')
    
    # add value labels on bars
    for i, val in enumerate(metrics_df[metric]):
        axes[idx].text(i, val + 0.02, f'{val:.3f}', ha='center', fontweight='bold')

plt.suptitle('Classification Metrics by Sentiment Class', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# accuracy analysis by star rating
star_accuracy = {}
for star in range(1, 6):
    subset = df[df['stars'] == star]
    if len(subset) > 0:
        acc = accuracy_score(subset['true_sentiment'], subset['sentiment'])
        star_accuracy[star] = acc

plt.figure(figsize=(10, 5))
plt.bar(star_accuracy.keys(), star_accuracy.values(), color='purple', edgecolor='black')
plt.title('Accuracy by Star Rating', fontsize=14, fontweight='bold')
plt.xlabel('Star Rating', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.xticks(range(1, 6))
plt.ylim([0, 1])
plt.grid(True, alpha=0.3, axis='y')

# add value labels
for star, acc in star_accuracy.items():
    plt.text(star, acc + 0.02, f'{acc:.3f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.show()

# additional analysis: sentiment score distribution by True/Predicted
if 'sentiment_score' in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # distribution by true sentiment
    for sentiment in classes:
        subset = df[df['true_sentiment'] == sentiment]
        axes[0].hist(subset['sentiment_score'], bins=30, alpha=0.5, label=sentiment)
    axes[0].set_title('Sentiment Score Distribution by True Sentiment')
    axes[0].set_xlabel('Sentiment Score')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # distribution by predicted sentiment
    for sentiment in classes:
        subset = df[df['sentiment'] == sentiment]
        axes[1].hist(subset['sentiment_score'], bins=30, alpha=0.5, label=sentiment)
    axes[1].set_title('Sentiment Score Distribution by Predicted Sentiment')
    axes[1].set_xlabel('Sentiment Score')
    axes[1].set_ylabel('Frequency')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# misclassification Analysis
df['correct'] = (df['true_sentiment'] == df['sentiment'])
misclassified = df[~df['correct']]

print("\n" + "="*60)
print("MISCLASSIFICATION ANALYSIS:")
print("="*60)
print(f"Total misclassified: {len(misclassified)} ({len(misclassified)/len(df)*100:.2f}%)")

if len(misclassified) > 0:
    print("\nMost common misclassifications:")
    misclass_counts = misclassified.groupby(['true_sentiment', 'sentiment']).size().reset_index(name='count')
    misclass_counts = misclass_counts.sort_values('count', ascending=False)
    print(misclass_counts.head(10))
    
    # example misclassified reviews
    print("\nSample of misclassified reviews:")
    sample = misclassified.head(5)
    for idx, row in sample.iterrows():
        print(f"\nStars: {row['stars']} | True: {row['true_sentiment']} | Pred: {row['sentiment']}")
        print(f"Score: {row['sentiment_score']:.4f}")
        review_text = str(row['review_text'])[:150] + "..." if len(str(row['review_text'])) > 150 else str(row['review_text'])
        print(f"Review: {review_text}")