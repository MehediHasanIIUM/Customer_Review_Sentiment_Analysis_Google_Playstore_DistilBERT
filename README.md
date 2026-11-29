# Customer Review Sentiment Analysis – Google Play Store (DistilBERT)

A Python project for collecting Google Play Store customer reviews, preprocessing and cleaning the text, performing sentiment analysis with **DistilBERT**, and evaluating the model's results.

The project uses reviews of the **Duolingo app** as its dataset.

## Project Workflow

1. **Scrape reviews** from Google Play Store.
2. **Clean and preprocess text**, including star-rating filtering, lemmatization, and other text-cleaning steps.
3. **Run sentiment analysis** using DistilBERT.
4. **Evaluate** the sentiment-analysis output.

## Repository Structure

```text
Customer_Review_Sentiment_Analysis_Google_Playstore_DistilBERT/
├── 1_Scrape_from_Google_Playstore.py
├── 2_Text_cleaning_StarFiltering_Lemmatization.py
├── 2.1_Text_cleaning_Englishwordsonly_characterlengthfilter.py
├── 3_Sentiment_analysis_distilbert.py
├── 4_Evaluation.py
├── Raw_Data/
│   └── Duolingo_Gapp_reviews.csv
├── Clean_Data/
│   └── Duolingo_Gapp_reviews_cleaned.csv
├── Output/
│   ├── Duolingo_Gapp_reviews_sentiment.csv
│   └── Project_Report.pdf
└── README.md
```

### Scripts and data

| File | Description |
|---|---|
| `1_Scrape_from_Google_Playstore.py` | Collects customer reviews from Google Play Store. |
| `2_Text_cleaning_StarFiltering_Lemmatization.py` | Cleans review text, applies star-rating filtering, and lemmatizes text. |
| `2.1_Text_cleaning_Englishwordsonly_characterlengthfilter.py` | Additional text-cleaning steps, including English-word and character-length filtering. |
| `3_Sentiment_analysis_distilbert.py` | Performs sentiment analysis using the DistilBERT model. |
| `4_Evaluation.py` | Evaluates the sentiment-analysis results. |
| `Raw_Data/Duolingo_Gapp_reviews.csv` | Raw scraped reviews. |
| `Clean_Data/Duolingo_Gapp_reviews_cleaned.csv` | Preprocessed/cleaned review dataset. |
| `Output/Duolingo_Gapp_reviews_sentiment.csv` | Reviews with sentiment-analysis output. |
| `Output/Project_Report.pdf` | Project report. |

## Prerequisites

Before running the project, make sure you have the following installed:

- **Python** (Python 3.10 or newer is a suggested environment; compatibility has not been verified against every version).
- **pip** for installing Python packages.
- **Git** (optional, for cloning the repository).
- A working internet connection for scraping Google Play Store reviews and downloading model/data resources.
- Sufficient memory and storage for the datasets and the DistilBERT model. A GPU is optional; PyTorch can also run on CPU, although inference may be slower.

### Python libraries

The scripts use the following libraries, based on their imports:

| Package | Purpose |
|---|---|
| `google-play-scraper` | Retrieve Google Play Store reviews. |
| `pandas`, `numpy` | Data handling and numerical operations. |
| `emoji`, `Unidecode`, `re` | Emoji handling, text normalization, and regular-expression cleaning. (`re` is part of Python's standard library.) |
| `spacy`, `nltk` | NLP processing, lemmatization, and language resources. |
| `langdetect` | Detect review language. |
| `pyspellchecker` | Spell-checking support during text cleaning. |
| `torch` | PyTorch model execution. |
| `transformers` | DistilBERT tokenizer and sequence-classification model. |
| `scikit-learn` | Evaluation metrics and classification reports. |
| `matplotlib`, `seaborn` | Evaluation visualizations. |
| `tqdm` | Progress bars. |

Install the dependencies in your activated virtual environment:

```bash
 pip install google-play-scraper pandas emoji Unidecode spacy nltk langdetect pyspellchecker numpy torch transformers scikit-learn matplotlib seaborn tqdm
```

The text-cleaning scripts may also require the spaCy English model and NLTK corpora. Download these resources if they are not already installed:

```bash
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('words')"
```

The exact versions of Python and libraries used for the original project are not currently pinned. For reproducibility, consider recording tested versions in a `requirements.txt` file.

## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd Customer_Review_Sentiment_Analysis_Google_Playstore_DistilBERT
```

### 2. Set up a Python environment

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

Install the project's dependencies. If a `requirements.txt` is provided, use:

```bash
pip install -r requirements.txt
```

If there is no dependency file yet, install the packages required by the scripts. Package requirements and versions should be documented in `requirements.txt` for reproducibility.

## How to Run

Run the scripts in pipeline order from the project directory:

```bash
python 1_Scrape_from_Google_Playstore.py
python 2_Text_cleaning_StarFiltering_Lemmatization.py
python 2.1_Text_cleaning_Englishwordsonly_characterlengthfilter.py
python 3_Sentiment_analysis_distilbert.py
python 4_Evaluation.py
```

> **Note:** The scripts may rely on local file paths, package installations, model downloads, or configuration values. Review and adjust these settings for your environment before running. If you already have the raw or cleaned datasets, you may be able to start from the relevant pipeline stage rather than scraping again.

## Dataset

The project dataset consists of customer reviews for the Duolingo Google Play Store app. The repository organizes the data into:

- **Raw data** – reviews collected from Google Play Store.
- **Clean data** – reviews after preprocessing.
- **Output** – sentiment-analysis results.

## Model

This project uses **DistilBERT** for sentiment analysis. DistilBERT is a distilled Transformer-based language model. The specific model configuration, labels, and evaluation procedure are defined in the project scripts and report.

## Results

The sentiment predictions are saved to:

```text
Output/Duolingo_Gapp_reviews_sentiment.csv
```

For detailed methodology, findings, and evaluation, see `Output/Project_Report.pdf`.

