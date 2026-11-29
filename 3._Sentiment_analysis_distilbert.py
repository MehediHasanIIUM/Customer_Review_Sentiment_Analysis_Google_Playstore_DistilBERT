import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import Dataset, DataLoader
import gc
from tqdm.auto import tqdm
import warnings
warnings.filterwarnings('ignore')

# set device (M4 mac)
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print(f"Using MPS (Apple Silicon) device")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("Using CPU device")

class ReviewDataset(Dataset):
    """memory efficient dataset for batch processing"""
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }

def analyze_sentiment_mps_optimized():
    # file paths
    input_path = '/Users/USERNAME/Desktop/Duolingo_Gapp_reviews_cleaned.csv'
    output_path = '/Users/USERNAME/Desktop/Duolingo_Gapp_reviews_sentiment.csv'
    
    print("Loading data...")
    df = pd.read_csv(input_path, dtype={'review_text': str})
    print(f"Loaded {len(df)} reviews")
    
    # filter out very short texts
    df = df[df['review_text'].str.len() > 3].copy()
    texts = df['review_text'].tolist()
    
    print("Loading DistilBERT tokenizer and model...")
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    
    # load tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    
    # create dataset and dataloader with optimal batch size
    dataset = ReviewDataset(texts, tokenizer, max_length=128)
    batch_size = 32 
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # load model
    model = DistilBertForSequenceClassification.from_pretrained(model_name)
    model.to(device)
    model.eval()
    
    # disable gradient computation for inference
    torch.set_grad_enabled(False)
    
    print(f"Analyzing sentiment on {device}...")
    all_sentiments = []
    all_scores = []
    
    # process in batches with progress bar
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing batches", unit="batch"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            # get probabilities using softmax
            probs = nn.functional.softmax(outputs.logits, dim=-1)
            
            # get predictions and scores
            scores, predicted = torch.max(probs, dim=1)
            
            # convert to labels
            for pred, score in zip(predicted.cpu().numpy(), scores.cpu().numpy()):
                sentiment = 'positive' if pred == 1 else 'negative'
                all_sentiments.append(sentiment)
                all_scores.append(float(score))
    
    # add results to dataframe
    df['sentiment'] = all_sentiments
    df['sentiment_score'] = all_scores
    
    # remove neutral/ambiguous reviews (scores between 0.4 and 0.6)
    initial_count = len(df)
    confidence_threshold = 0.6  # only keep highly confident predictions
    df_confident = df[(df['sentiment_score'] >= confidence_threshold)].copy()
    
    # Alternative: remove scores around 0.5
    # df_confident = df[(df['sentiment_score'] <= 0.4) | (df['sentiment_score'] >= 0.6)].copy()
    
    removed_count = initial_count - len(df_confident)
    
    print(f"\nFiltering results:")
    print(f"  Initial reviews: {initial_count}")
    print(f"  Confident reviews (score >= {confidence_threshold}): {len(df_confident)}")
    print(f"  Removed ambiguous reviews: {removed_count}")
    
    # analyze sentiment distribution
    pos_count = (df_confident['sentiment'] == 'positive').sum()
    neg_count = (df_confident['sentiment'] == 'negative').sum()
    
    print(f"\nSentiment distribution:")
    print(f"  Positive: {pos_count} ({pos_count/len(df_confident)*100:.1f}%)")
    print(f"  Negative: {neg_count} ({neg_count/len(df_confident)*100:.1f}%)")
    
    # compare with star ratings if available
    if 'stars' in df_confident.columns:
        print(f"\nCorrelation with star ratings:")
        pos_stars = df_confident[df_confident['sentiment'] == 'positive']['stars'].mean()
        neg_stars = df_confident[df_confident['sentiment'] == 'negative']['stars'].mean()
        print(f"  Average stars for positive sentiment: {pos_stars:.2f}")
        print(f"  Average stars for negative sentiment: {neg_stars:.2f}")
    
    # save results
    df_confident = df_confident.reset_index(drop=True)
    df_confident.to_csv(output_path, index=False)
    
    print(f"\n Results saved to: {output_path}")
    
    # show samples
    print("\n" + "="*60)
    print("SAMPLE REVIEWS WITH SENTIMENT")
    print("="*60)
    
    for i in range(min(5, len(df_confident))):
        row = df_confident.iloc[i]
        print(f"\nReview {i+1}:")
        print(f"Sentiment: {row['sentiment'].upper()} (confidence: {row['sentiment_score']:.3f})")
        if 'stars' in row:
            print(f"Stars: {'⭐' * int(row['stars'])} ({row['stars']})")
        print(f"Text: {row['review_text'][:150]}...")
        print("-" * 60)
    
    # clean up memory
    del model, tokenizer, dataset, dataloader
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    
    return df_confident

# Alternative: Using pipeline with MPS support
def analyze_sentiment_pipeline_mps():
    """Simpler version using HuggingFace pipeline with MPS support"""
    from transformers import pipeline
    
    input_path = '/Users/USERNAME/Desktop/Duolingo_Gapp_reviews_cleaned.csv'
    output_path = '/Users/USERNAME/Desktop/Duolingo_Gapp_reviews_sentiment.csv'
    
    print("Loading data...")
    df = pd.read_csv(input_path, dtype={'review_text': str})
    df = df[df['review_text'].str.len() > 3].copy()
    texts = df['review_text'].tolist()
    
    print("Initializing sentiment analysis pipeline for MPS...")
    
    # Create pipeline with MPS device
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=device if device.type == 'mps' else -1,
        truncation=True,
        max_length=128,
        batch_size=16  # Smaller batch size for MPS memory
    )
    
    # Process in batches
    print("Analyzing sentiment...")
    batch_size = 16
    results = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Processing"):
        batch = texts[i:i+batch_size]
        try:
            batch_results = sentiment_pipeline(batch)
            results.extend(batch_results)
        except Exception as e:
            print(f"Error in batch {i}: {e}")
            # Add neutral placeholder for failed batches
            results.extend([{"label": "NEGATIVE", "score": 0.5}] * len(batch))
    
    # Process results
    df['sentiment'] = ['positive' if r['label'] == 'POSITIVE' else 'negative' for r in results]
    df['sentiment_score'] = [r['score'] for r in results]
    
    # Filter for high confidence
    df = df[df['sentiment_score'] >= 0.6].copy()
    df = df.reset_index(drop=True)
    
    # Save
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Results saved to: {output_path}")
    print(f"Total confident reviews: {len(df)}")
    
    return df

# Main execution
if __name__ == "__main__":
    print("="*70)
    print("DISTILBERT SENTIMENT ANALYSIS - APPLE M4 OPTIMIZED")
    print("="*70)
    
    # check pytorch MPS support
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("MPS (Metal Performance Shaders) is available")
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   Device set to: {device}")
    else:
        print("MPS not available, falling back to CPU")
        print(" Consider updating PyTorch for M4 support")
    
    # run the optimized version
    try:
        df = analyze_sentiment_mps_optimized()
        
        # additional analysis
        print("\n" + "="*70)
        print("ADDITIONAL ANALYSIS")
        print("="*70)
        
        # sentiment score distribution
        print("\nSentiment Score Distribution:")
        print(df['sentiment_score'].describe())
        
        # top positive and negative reviews by confidence
        print("\nMost Confident Positive Reviews:")
        top_pos = df[df['sentiment'] == 'positive'].nlargest(3, 'sentiment_score')
        for idx, row in top_pos.iterrows():
            print(f"  Score: {row['sentiment_score']:.3f} - {row['review_text'][:100]}...")
        
        print("\nMost Confident Negative Reviews:")
        top_neg = df[df['sentiment'] == 'negative'].nlargest(3, 'sentiment_score')
        for idx, row in top_neg.iterrows():
            print(f"  Score: {row['sentiment_score']:.3f} - {row['review_text'][:100]}...")
            
    except Exception as e:
        print(f"Error in main execution: {e}")
        print("\nTrying alternative pipeline method...")
        df = analyze_sentiment_pipeline_mps()