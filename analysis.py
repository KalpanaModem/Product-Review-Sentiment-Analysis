
import pandas as pd
from collections import Counter


def load_processed_data():
    return pd.read_csv("data/processed_reviews.csv")


def word_frequency(texts, top_n=20):
    word_counts = Counter()

    for text in texts.dropna():
        words = str(text).split()
        word_counts.update(words)

    return pd.DataFrame(
        word_counts.most_common(top_n),
        columns=["Word", "Frequency"]
    )


def get_positive_words(df, top_n=20):
    positive_reviews = df[
        df["Sentiment"] == "Positive"
    ]

    return word_frequency(
        positive_reviews["Cleaned_Text"], top_n
    )


def get_negative_words(df, top_n=20):
    negative_reviews = df[
        df["Sentiment"] == "Negative"
    ]

    return word_frequency(
        negative_reviews["Cleaned_Text"], top_n
    )


def get_sentiment_distribution(df):
    return (
        df["Sentiment"]
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Count")
    )


def get_rating_distribution(df):
    return (
        df["Score"]
        .value_counts()
        .sort_index()
        .rename_axis("Rating")
        .reset_index(name="Count")
    )


def get_statistics(df):
    total = len(df)
    positive = int((df["Sentiment"] == "Positive").sum())
    negative = int((df["Sentiment"] == "Negative").sum())

    return {
        "total_reviews": total,
        "positive_reviews": positive,
        "negative_reviews": negative,
        "positive_percentage": round(
            positive / total * 100, 2
        ) if total else 0,
        "negative_percentage": round(
            negative / total * 100, 2
        ) if total else 0,
        "average_rating": round(df["Score"].mean(), 2)
    }


if __name__ == "__main__":
    df = load_processed_data()

    print("\nDATASET STATISTICS")
    print("-" * 40)

    for key, value in get_statistics(df).items():
        print(f"{key}: {value}")

    positive_words = get_positive_words(df)
    negative_words = get_negative_words(df)

    print("\nTOP 20 WORDS IN POSITIVE REVIEWS")
    print("-" * 40)
    print(positive_words.to_string(index=False))

    print("\nTOP 20 WORDS IN NEGATIVE REVIEWS")
    print("-" * 40)
    print(negative_words.to_string(index=False))

    positive_words.to_csv(
        "data/positive_words.csv", index=False
    )

    negative_words.to_csv(
        "data/negative_words.csv", index=False
    )

    print("\nSENTIMENT DISTRIBUTION")
    print(get_sentiment_distribution(df))

    print("\nRATING DISTRIBUTION")
    print(get_rating_distribution(df))

    print("\nAnalysis completed successfully!")
