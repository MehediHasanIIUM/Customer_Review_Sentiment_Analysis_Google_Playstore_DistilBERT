import pandas as pd
import re
from spellchecker import SpellChecker
import nltk
from nltk.corpus import words as nltk_words

def clean_reviews_properly():
    file_path = '/Users/USERNAME/Desktop/Duolingo_Gapp_reviews_cleaned.csv'
    df = pd.read_csv(file_path)
    
    print(f"Original shape: {df.shape}")
    print(f"Processing {len(df)} reviews...")
    
    # spell checker and nltk load english words
    spell = SpellChecker(language='en')
    try:
        english_words = set(nltk_words.words())
    except:
        nltk.download('words')
        english_words = set(nltk_words.words())
    print(f"Loaded {len(english_words)} English words from dictionary")

    
    def is_english_word(word):

        word_lower = word.lower()
        
        # check for duolingo
        if 'duolingo' in word_lower:
            return True
        
        # check in spell checker dictionary
        if word_lower in spell:
            return True
        
        # check in nltk words
        if word_lower in english_words:
            return True
        
        # check if its a number
        if word_lower.replace(',', '').replace('.', '').isdigit():
            return True
        
        return False
    
    def clean_text(text):
        if not isinstance(text, str):
            return ""
        
        tokens = text.split()
        cleaned_tokens = []
        
        for token in tokens:
            # check if token is english
            if is_english_word(token):
                cleaned_tokens.append(token)
            else:
                # remove common suffixes/prefixes and check again
                base_token = token.lower()
                base_token = re.sub(r'[^\w\s]', '', base_token)
                
                # check variations
                if is_english_word(base_token):
                    cleaned_tokens.append(token)
                # check if its a compound word with english parts
                elif '-' in token:
                    parts = token.split('-')
                    if any(is_english_word(part) for part in parts):
                        cleaned_tokens.append(token)
                elif "'" in token:
                    parts = token.split("'")
                    if any(is_english_word(part) for part in parts):
                        cleaned_tokens.append(token)
        
        return ' '.join(cleaned_tokens)
    
    # clean the text
    print("Cleaning text...")
    df['review_text'] = df['review_text'].apply(clean_text)
    
    # remove rows with empty review_text
    print("Removing empty rows...")
    initial_count = len(df)
    df = df[df['review_text'].astype(str).str.strip() != ""]
    empty_removed = initial_count - len(df)
    print(f"Removed {empty_removed} empty rows")
    
    # remove rows with review_text less than 10 characters
    print("Removing rows with review_text less than 10 characters...")
    initial_count = len(df)
    df = df[df['review_text'].astype(str).str.len() >= 10]
    short_removed = initial_count - len(df)
    print(f"Removed {short_removed} rows with review_text < 10 characters")
    
    # reset index
    df = df.reset_index(drop=True)
    
    # save cleaned data
    df.to_csv(file_path, index=False)
    
    print(f"\n File cleaned and saved: {file_path}")
    print(f"Original rows: {initial_count}")
    print(f"Final rows: {len(df)}")
    print(f"Total rows removed: {empty_removed + short_removed}")
    
    # cleaned sample
    print("\nSample cleaned reviews:")
    for i in range(min(5, len(df))):
        review = df['review_text'].iloc[i]
        print(f"Review {i+1} ({len(review)} chars): {review[:150]}...")
    
    return df

# run the cleaner
df = clean_reviews_properly()