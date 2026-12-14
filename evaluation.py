
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


def load_model_comparison():
    return pd.read_csv("models/model_comparison.csv")


def load_evaluation_results():
    with open("models/evaluation_results.json", "r") as file:
        return json.load(file)


def get_best_model():
    with open("models/best_model.json", "r") as file:
        return json.load(file)


def get_confusion_matrix(model_name):
    results = load_evaluation_results()

    return np.array(
        results[model_name]["confusion_matrix"]
    )


def get_classification_report(model_name):
    results = load_evaluation_results()

    report = results[model_name]["classification_report"]

    return pd.DataFrame(report).transpose()


def plot_confusion_matrix(model_name):
    results = load_evaluation_results()

    matrix = np.array(
        results[model_name]["confusion_matrix"]
    )

    labels = results[model_name]["labels"]

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(
        cmap="Blues",
        ax=ax,
        colorbar=False,
        values_format="d"
    )

    ax.set_title(f"{model_name} - Confusion Matrix")

    fig.tight_layout()

    return fig


def plot_model_comparison():
    df = load_model_comparison()

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "Macro_F1"
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    df.set_index("Model")[metrics].plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Machine Learning Model Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    return fig


if __name__ == "__main__":

    os.makedirs("assets", exist_ok=True)

    print("\nMODEL PERFORMANCE COMPARISON")
    print("-" * 60)

    print(load_model_comparison().to_string(index=False))

    best = get_best_model()

    print("\nBest Model:", best["best_model"])

    for model in ["Naive Bayes", "Logistic Regression"]:

        print(f"\n{model} Classification Report")
        print(get_classification_report(model))

        fig = plot_confusion_matrix(model)

        filename = model.lower().replace(" ", "_")

        fig.savefig(
            f"assets/{filename}_confusion_matrix.png",
            dpi=200
        )

        plt.close(fig)

    fig = plot_model_comparison()

    fig.savefig(
        "assets/model_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\nEvaluation completed successfully!")
    print("Graphs saved inside assets folder.")
