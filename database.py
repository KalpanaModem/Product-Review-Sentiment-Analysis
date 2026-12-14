
import sqlite3
import pandas as pd

from datetime import datetime

DB_PATH = "data/reviews.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_name TEXT,
                review TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                confidence REAL,
                model TEXT,
                created_at TEXT
            )
        """)


def save_prediction(product_name, review, sentiment,
                    confidence, model):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO predictions (
                product_name,
                review,
                sentiment,
                confidence,
                model,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            product_name,
            review,
            sentiment,
            float(confidence),
            model,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


def get_prediction_history():

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT * FROM predictions
            ORDER BY id DESC
        """, conn)


def search_predictions(keyword):

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT * FROM predictions
            WHERE product_name LIKE ?
            OR review LIKE ?
            OR sentiment LIKE ?
            ORDER BY id DESC
        """, conn, params=(
            f"%{keyword}%",
            f"%{keyword}%",
            f"%{keyword}%"
        ))


def delete_prediction(prediction_id):

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM predictions WHERE id = ?",
            (prediction_id,)
        )


def clear_history():

    with get_connection() as conn:

        conn.execute("DELETE FROM predictions")


def get_history_statistics():

    df = get_prediction_history()

    total = len(df)

    positive = int(
        (df["sentiment"] == "Positive").sum()
    )

    negative = int(
        (df["sentiment"] == "Negative").sum()
    )

    return {
        "total": total,
        "positive": positive,
        "negative": negative,
        "average_confidence": round(
            df["confidence"].mean(), 2
        ) if total else 0
    }


if __name__ == "__main__":

    initialize_database()

    print("Database created successfully!")
    print("Database location:", DB_PATH)

    print("\nPrediction History:")
    print(get_prediction_history())

    print("\nDatabase Statistics:")
    print(get_history_statistics())
