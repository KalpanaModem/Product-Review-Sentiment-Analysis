
import os
import time
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def train_models():

    os.makedirs("models", exist_ok=True)

    print("Loading processed dataset...")

    df = pd.read_csv("data/processed_reviews.csv")
    df = df.dropna(subset=["Cleaned_Text", "Sentiment"])

    X = df["Cleaned_Text"]
    y = df["Sentiment"]

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # TF-IDF feature extraction
    print("\nExtracting TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    joblib.dump(
        vectorizer,
        "models/tfidf_vectorizer.joblib"
    )

    # Define machine learning models
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.5),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    }

    results = []
    detailed_results = {}

    for name, model in models.items():

        print("\n" + "=" * 50)
        print("Training:", name)

        start_time = time.time()

        model.fit(X_train_tfidf, y_train)

        training_time = time.time() - start_time

        predictions = model.predict(X_test_tfidf)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=["Negative", "Positive"]
        )

        report = classification_report(
            y_test,
            predictions,
            labels=["Negative", "Positive"],
            output_dict=True,
            zero_division=0
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Weighted F1-score: {f1:.4f}")
        print(f"Macro F1-score: {macro_f1:.4f}")
        print(f"Training time: {training_time:.2f} seconds")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            model,
            f"models/{filename}.joblib"
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "Macro_F1": macro_f1,
            "Training_Time": training_time
        })

        detailed_results[name] = {
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "labels": ["Negative", "Positive"]
        }

    # Save performance comparison
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "models/model_comparison.csv",
        index=False
    )

    with open(
        "models/evaluation_results.json", "w"
    ) as file:
        json.dump(detailed_results, file, indent=4)

    # Select best model using Macro F1-score
    best_model = results_df.loc[
        results_df["Macro_F1"].idxmax(), "Model"
    ]

    best_filename = best_model.lower().replace(" ", "_")

    with open("models/best_model.json", "w") as file:
        json.dump({
            "best_model": best_model,
            "filename": f"{best_filename}.joblib",
            "selection_metric": "Macro F1-score"
        }, file, indent=4)

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    print(results_df.to_string(index=False))

    print("\nBest Model:", best_model)
    print("\nAll models saved successfully!")


if __name__ == "__main__":
    train_models()
