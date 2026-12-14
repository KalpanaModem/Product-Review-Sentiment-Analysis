
import re
import html
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()

# Preserve words that influence sentiment
stop_words = set(ENGLISH_STOP_WORDS) - {
    "not", "no", "never", "nor", "nothing",
    "neither", "none", "cannot", "very"
}


def clean_text(text):
    if pd.isna(text):
        return ""

    text = html.unescape(str(text)).lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Expand negative contractions
    text = text.replace("can't", "can not")
    text = text.replace("won't", "will not")
    text = text.replace("n't", " not")

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove numbers and punctuation
    text = re.sub(r"[^a-z\s]", " ", text)

    # Tokenization
    words = text.split()

    # Stop word removal and stemming
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


def load_dataset(path="data/Reviews.csv", sample_size=50000):
    df = pd.read_csv(path, usecols=["Score", "Text"])

    # Remove missing values
    df = df.dropna(subset=["Score", "Text"])

    # Remove neutral reviews
    df = df[df["Score"].isin([1, 2, 4, 5])].copy()

    # Remove duplicate reviews
    df = df.drop_duplicates(subset=["Text"])

    # Assign sentiment labels
    df["Sentiment"] = df["Score"].apply(
        lambda score: "Positive" if score >= 4 else "Negative"
    )

    # Stratified sampling
    if len(df) > sample_size:
        from sklearn.model_selection import train_test_split

        df, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["Sentiment"],
            random_state=42
        )

    df = df.copy()

    # Clean review text
    df["Cleaned_Text"] = df["Text"].apply(clean_text)

    # Remove empty reviews
    df = df[df["Cleaned_Text"].str.strip() != ""]

    return df.reset_index(drop=True)


if __name__ == "__main__":
    print("Loading and preprocessing dataset...")

    df = load_dataset()

    print("\nPreprocessing completed successfully!")
    print("Total reviews:", len(df))

    print("\nSentiment distribution:")
    print(df["Sentiment"].value_counts())

    print("\nSample cleaned reviews:")
    print(df[["Text", "Cleaned_Text", "Sentiment"]].head())

    df.to_csv("data/processed_reviews.csv", index=False)

    print("\nSaved to data/processed_reviews.csv")
