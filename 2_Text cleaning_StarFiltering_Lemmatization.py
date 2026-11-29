import pandas as pd
import re, emoji
from unidecode import unidecode
import spacy, nltk
from nltk.corpus import stopwords
from langdetect import detect, DetectorFactory, LangDetectException
import warnings, os

warnings.filterwarnings('ignore')
DetectorFactory.seed = 0


INPUT_FILE = "/Users/USERNAME/Desktop/Duolingo_Gapp_reviews.csv"
BASE_OUTPUT_FILE = INPUT_FILE.replace(".csv", "_cleaned.csv")
CHUNK_SIZE = 5000

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
try:
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])


def detect_lang(text):
    try:
        return detect(text) if isinstance(text, str) and len(text.strip()) >= 10 else 'unknown'
    except LangDetectException:
        return 'unknown'

def clean_text(text, lowercase=True, remove_accents=True, remove_emoji=True, remove_html_url=True,
               remove_special_chars=True, remove_numbers=True, normalize_elongations=True):
    if not isinstance(text, str): return ''
    
    if lowercase:
        text = text.lower()
    if remove_accents:
        text = unidecode(text)
    if remove_emoji:
        text = emoji.replace_emoji(text, replace='')
    if remove_html_url:
        text = re.sub(r'<.*?>|http\S+|www\S+', '', text)
    if remove_numbers:
        text = re.sub(r'\d+', '', text)
    if normalize_elongations:
        text = re.sub(r'(.)\1{2,}', r'\1\1', text)
    if remove_special_chars:
        text = re.sub(r'[^a-zA-Z\s.,!?-]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text or '[EMPTY]'

def lemmatize_texts(texts, filter_pos=None, remove_stopwords=True, batch_size=500):
    results = []
    for i in range(0, len(texts), batch_size):
        docs = list(nlp.pipe(texts[i:i+batch_size], batch_size=50, n_process=1))
        for doc in docs:
            tokens = []
            for t in doc:
                if t.is_alpha and len(t.text) > 2:
                    if remove_stopwords and t.lemma_.lower() in stop_words:
                        continue
                    if filter_pos and t.pos_ not in filter_pos:
                        continue
                    tokens.append(t.lemma_.lower())
            results.append(" ".join(tokens))
    return results

# cleaning Options
print("Select preprocessing steps to run (comma-separated numbers):")
print("1: Filter 1-3 star reviews")
print("2: Lowercase")
print("3: Remove accents")
print("4: Remove emojis, HTML, URLs, special characters, extra whitespaces")
print("5: Lemmatization")
print("6: Filter stopwords")
print("7: Normalize elongations")
print("8: Remove numbers")
print("9: Keep only POS (NOUN, VERB, ADJ)")

choices = input("Enter your choices (e.g., 1,4,5): ")
choices = set(c.strip() for c in choices.split(","))

# load
if os.path.exists(BASE_OUTPUT_FILE):
    print(f"Loading existing cleaned file: {BASE_OUTPUT_FILE}")
    df = pd.read_csv(BASE_OUTPUT_FILE)
else:
    print(f"Loading raw input file: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

# ensure columns
if 'stars' not in df.columns or 'review_text' not in df.columns:
    raise ValueError("CSV must contain 'stars' and 'review_text' columns")

# filter stars
if '1' in choices:
    df["stars"] = pd.to_numeric(df["stars"], errors='coerce')
    df = df[df["stars"].between(1,3)].copy()
    print(f"Filtered 1-3 star reviews: {len(df)} records")
    df.to_csv(BASE_OUTPUT_FILE, index=False)
    print(f"Saved to {BASE_OUTPUT_FILE}")
    choices.remove('1')  # Remove to avoid rerun

# text cleaning
if any(opt in choices for opt in ['2','3','4','7','8']):
    lower = '2' in choices
    accents = '3' in choices
    emojis_html = '4' in choices
    normalize_elong = '7' in choices
    remove_nums = '8' in choices
    
    print("Cleaning text...")
    df["review_text"] = df["review_text"].apply(
        lambda x: clean_text(
            x,
            lowercase=lower,
            remove_accents=accents,
            remove_emoji=emojis_html,
            remove_html_url=emojis_html,
            remove_special_chars=emojis_html,
            remove_numbers=remove_nums,
            normalize_elongations=normalize_elong
        )
    )
    df = df[df["review_text"].str.len() > 3]
    df.to_csv(BASE_OUTPUT_FILE, index=False)
    print(f"Text cleaned and saved to {BASE_OUTPUT_FILE}")
    for opt in ['2','3','4','7','8']: choices.discard(opt)

# lemmatization
if any(opt in choices for opt in ['5','6','9']):
    filter_pos = None
    if '9' in choices:
        filter_pos = {'NOUN','VERB','ADJ'}
    remove_stop = '6' in choices
    
    texts = df["review_text"].tolist()
    print("Lemmatizing...")
    df["review_text"] = lemmatize_texts(texts, filter_pos=filter_pos, remove_stopwords=remove_stop)
    df = df[df["review_text"].str.len() > 3]
    df.to_csv(BASE_OUTPUT_FILE, index=False)
    print(f"Lemmatization complete and saved to {BASE_OUTPUT_FILE}")
