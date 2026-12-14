
import json
import joblib
import pandas as pd

from functools import lru_cache
from preprocessing import clean_text


@lru_cache(maxsize=1)
def load_vectorizer():
    return joblib.load(
        "models/tfidf_vectorizer.joblib"
    )


def get_best_model_name():
    with open("models/best_model.json", "r") as file:
        details = json.load(file)

    return details["best_model"]


@lru_cache(maxsize=2)
def load_model(model_name):

    filenames = {
        "Naive Bayes": "naive_bayes.joblib",
        "Logistic Regression": "logistic_regression.joblib"
    }

    if model_name not in filenames:
        raise ValueError("Invalid model name.")

    return joblib.load(
        f"models/{filenames[model_name]}"
    )


def predict_sentiment(review, model_name=None):

    if not isinstance(review, str) or not review.strip():
        return {"error": "Please enter a valid review."}

    if model_name is None or model_name == "Best Model":
        model_name = get_best_model_name()

    cleaned_review = clean_text(review)

    if not cleaned_review.strip():
        return {"error": "Review contains no meaningful words."}

    vectorizer = load_vectorizer()
    model = load_model(model_name)

    features = vectorizer.transform([cleaned_review])

    if features.nnz == 0:
        return {
            "error": "No recognized words found in the model vocabulary."
        }

    prediction = model.predict(features)[0]

    probabilities = model.predict_proba(features)[0]

    probability_dict = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_, probabilities
        )
    }

    confidence = max(probabilities) * 100

    return {
        "review": review,
        "cleaned_review": cleaned_review,
        "sentiment": str(prediction),
        "confidence": round(float(confidence), 2),
        "positive_probability": round(
            probability_dict.get("Positive", 0) * 100, 2
        ),
        "negative_probability": round(
            probability_dict.get("Negative", 0) * 100, 2
        ),
        "model": model_name
    }


def compare_predictions(review):

    results = []

    for model_name in [
        "Naive Bayes",
        "Logistic Regression"
    ]:

        result = predict_sentiment(review, model_name)
        results.append(result)

    return pd.DataFrame(results)


def batch_predict(reviews, model_name=None):

    results = []

    for review in reviews:

        if pd.isna(review):
            result = {"error": "Missing review"}
        else:
            result = predict_sentiment(
                str(review), model_name
            )

        result["review"] = review
        results.append(result)

    return pd.DataFrame(results)


if __name__ == "__main__":

    print("\nREVIEWSENSE - SENTIMENT PREDICTOR")
    print("Type exit to close the program.")

    while True:

        review = input("\nEnter product review: ")

        if review.lower().strip() == "exit":
            print("Program closed.")
            break

        result = predict_sentiment(review)

        if "error" in result:
            print(result["error"])
            continue

        print("\nSentiment:", result["sentiment"])
        print("Confidence:", result["confidence"], "%")
        print("Model:", result["model"])

        print(
            "Positive Probability:",
            result["positive_probability"], "%"
        )

        print(
            "Negative Probability:",
            result["negative_probability"], "%"
        )

        print("\nMODEL COMPARISON")

        comparison = compare_predictions(review)

        print(
            comparison[
                ["model", "sentiment", "confidence"]
            ].to_string(index=False)
        )
