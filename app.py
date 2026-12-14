
import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from wordcloud import WordCloud

from analysis import (
    load_processed_data,
    get_statistics,
    get_positive_words,
    get_negative_words,
    get_sentiment_distribution,
    get_rating_distribution
)

from predictor import (
    predict_sentiment,
    compare_predictions,
    batch_predict
)

from evaluation import (
    load_model_comparison,
    get_best_model,
    get_classification_report,
    get_confusion_matrix
)

from database import (
    initialize_database,
    save_prediction,
    get_prediction_history,
    search_predictions,
    delete_prediction,
    clear_history,
    get_history_statistics
)


# PAGE CONFIGURATION

st.set_page_config(
    page_title="ReviewSense",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM STYLING

st.markdown("""
<style>

.stApp {
    background-color: #0F172A;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #334155;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #334155;
}

[data-testid="stMetricValue"] {
    color: #A5B4FC;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1;
}

.stButton > button {
    background-color: #6366F1;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background-color: #4F46E5;
    color: white;
}

.hero {
    padding: 30px;
    background: linear-gradient(
        120deg, #312E81, #1E293B
    );
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #4338CA;
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 36px;
}

.hero p {
    color: #CBD5E1;
    font-size: 16px;
}

.positive-card {
    background-color: #064E3B;
    border: 1px solid #10B981;
    border-radius: 15px;
    padding: 24px;
    text-align: center;
    color: #D1FAE5;
}

.negative-card {
    background-color: #7F1D1D;
    border: 1px solid #EF4444;
    border-radius: 15px;
    padding: 24px;
    text-align: center;
    color: #FEE2E2;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)


# CHECK REQUIRED FILES

required_files = [
    "data/processed_reviews.csv",
    "models/tfidf_vectorizer.joblib",
    "models/naive_bayes.joblib",
    "models/logistic_regression.joblib",
    "models/model_comparison.csv",
    "models/evaluation_results.json",
    "models/best_model.json"
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Required project files are missing.")

    for path in missing_files:
        st.write(path)

    st.info(
        "Run preprocessing.py and train_model.py first."
    )

    st.stop()


# INITIALIZE DATABASE

initialize_database()


# CACHE DATASET

@st.cache_data
def get_dataset():
    return load_processed_data()


df = get_dataset()
stats = get_statistics(df)

POSITIVE_COLOR = "#10B981"
NEGATIVE_COLOR = "#EF4444"
PRIMARY_COLOR = "#818CF8"

SENTIMENT_COLORS = {
    "Positive": POSITIVE_COLOR,
    "Negative": NEGATIVE_COLOR
}


# CHART STYLING

def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=50, b=20),
        legend_title_text=""
    )

    return fig


def page_header(title, description):

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# SIDEBAR

with st.sidebar:

    st.title("ReviewSense")

    st.caption("Customer Sentiment Intelligence")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Sentiment Analyzer",
            "Batch Analysis",
            "Word Explorer",
            "Model Performance",
            "Prediction History"
        ]
    )

    st.divider()

    st.subheader("System Overview")

    st.write("Dataset: Amazon Fine Food Reviews")

    st.write(
        f"Reviews: {len(df):,}"
    )

    st.write(
        "Best model:",
        get_best_model()["best_model"]
    )

    st.success("Models loaded successfully")

    st.divider()

    st.caption(
        "Python | NLP | Machine Learning | SQLite"
    )


# ==========================================
# PAGE 1: DASHBOARD
# ==========================================

if page == "Dashboard":

    page_header(
        "Customer Sentiment Dashboard",
        "Discover customer opinions, review patterns "
        "and machine learning insights."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Reviews",
        f"{stats['total_reviews']:,}"
    )

    c2.metric(
        "Positive Reviews",
        f"{stats['positive_reviews']:,}"
    )

    c3.metric(
        "Negative Reviews",
        f"{stats['negative_reviews']:,}"
    )

    c4.metric(
        "Average Rating",
        f"{stats['average_rating']:.2f}/5"
    )

    st.caption(
        "Statistics are based on the processed sample. "
        "Neutral reviews are excluded."
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Sentiment Distribution")

        sentiment_df = get_sentiment_distribution(df)

        fig = px.pie(
            sentiment_df,
            names="Sentiment",
            values="Count",
            hole=0.65,
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.subheader("Customer Rating Distribution")

        rating_df = get_rating_distribution(df)

        fig = px.bar(
            rating_df,
            x="Rating",
            y="Count",
            color="Rating",
            color_continuous_scale="Purples",
            text_auto=True
        )

        fig.update_layout(
            coloraxis_showscale=False
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.divider()

    st.subheader("Sentiment Overview")

    c1, c2 = st.columns(2)

    with c1:

        st.write(
            f"Positive Reviews: "
            f"{stats['positive_percentage']}%"
        )

        st.progress(
            stats["positive_percentage"] / 100
        )

    with c2:

        st.write(
            f"Negative Reviews: "
            f"{stats['negative_percentage']}%"
        )

        st.progress(
            stats["negative_percentage"] / 100
        )

    st.divider()

    st.subheader("Explore Customer Reviews")

    selected_sentiment = st.selectbox(
        "Filter by sentiment",
        ["All", "Positive", "Negative"]
    )

    search = st.text_input(
        "Search review text",
        placeholder="Search for taste, quality, price..."
    )

    filtered_df = df.copy()

    if selected_sentiment != "All":

        filtered_df = filtered_df[
            filtered_df["Sentiment"] == selected_sentiment
        ]

    if search:

        filtered_df = filtered_df[
            filtered_df["Text"].str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ]

    st.write(
        f"Matching reviews: {len(filtered_df):,}"
    )

    st.dataframe(
        filtered_df[
            ["Score", "Text", "Sentiment"]
        ].head(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Reviews",
        filtered_df.to_csv(index=False),
        "filtered_reviews.csv",
        "text/csv"
    )


# ==========================================
# PAGE 2: SENTIMENT ANALYZER
# ==========================================

elif page == "Sentiment Analyzer":

    page_header(
        "Sentiment Analyzer",
        "Enter a product review and discover "
        "its predicted sentiment instantly."
    )

    left, right = st.columns([3, 2])

    with left:

        product_name = st.text_input(
            "Product Name",
            placeholder="Example: Cadbury Dairy Milk"
        )

        review = st.text_area(
            "Customer Review",
            height=180,
            placeholder="Enter your product review here..."
        )

        st.caption(
            f"Words: {len(review.split())} | "
            f"Characters: {len(review)}"
        )

        model_name = st.selectbox(
            "Select Machine Learning Model",
            [
                "Best Model",
                "Naive Bayes",
                "Logistic Regression"
            ]
        )

        analyze = st.button(
            "Analyze Sentiment",
            type="primary"
        )

    with right:

        st.subheader("Try These Examples")

        st.success(
            "This chocolate tastes amazing and "
            "is worth every penny."
        )

        st.error(
            "Terrible quality and damaged packaging. "
            "I will never buy this again."
        )

        st.info(
            "The taste is good but the quantity "
            "is too small for the price."
        )

    if analyze:

        if not review.strip():

            st.warning("Please enter a customer review.")

        else:

            result = predict_sentiment(
                review,
                model_name
            )

            if "error" in result:

                st.error(result["error"])

            else:

                save_prediction(
                    product_name or "Unnamed Product",
                    review,
                    result["sentiment"],
                    result["confidence"],
                    result["model"]
                )

                st.session_state["last_prediction"] = result

    if "last_prediction" in st.session_state:

        result = st.session_state["last_prediction"]

        st.divider()

        st.subheader("Prediction Result")

        sentiment = result["sentiment"]

        card_class = (
            "positive-card"
            if sentiment == "Positive"
            else "negative-card"
        )

        st.markdown(
            f"""
            <div class="{card_class}">
                <h2>{sentiment} Sentiment</h2>
                <h1>{result['confidence']:.2f}%</h1>
                <p>Model Confidence</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            f"Prediction for: {result['review']}"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Positive Probability",
            f"{result['positive_probability']:.2f}%"
        )

        c2.metric(
            "Negative Probability",
            f"{result['negative_probability']:.2f}%"
        )

        probability_df = pd.DataFrame({
            "Sentiment": ["Positive", "Negative"],
            "Probability": [
                result["positive_probability"],
                result["negative_probability"]
            ]
        })

        fig = px.bar(
            probability_df,
            x="Probability",
            y="Sentiment",
            orientation="h",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text_auto=".2f"
        )

        fig.update_xaxes(range=[0, 100])

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.write(
            "**Model used:**",
            result["model"]
        )

        with st.expander("View Text Preprocessing"):

            st.write("Original Review")

            st.write(result["review"])

            st.write("Cleaned Review")

            st.code(result["cleaned_review"])

        st.subheader("Compare Both Models")

        comparison = compare_predictions(
            result["review"]
        )

        st.dataframe(
            comparison[
                ["model", "sentiment", "confidence"]
            ],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Confidence is a model-estimated probability, "
            "not a guarantee of correctness. "
            "Neutral and mixed reviews are classified "
            "into one of the two supported classes."
        )


# ==========================================
# PAGE 3: BATCH ANALYSIS
# ==========================================

elif page == "Batch Analysis":

    page_header(
        "Batch Review Analysis",
        "Upload a CSV file and analyze "
        "multiple customer reviews."
    )

    sample_df = pd.DataFrame({
        "Product": [
            "Chocolate",
            "Coffee",
            "Biscuits"
        ],
        "Review": [
            "Excellent taste and great quality",
            "Terrible taste and waste of money",
            "Very fresh and delicious"
        ]
    })

    st.download_button(
        "Download Sample CSV Template",
        sample_df.to_csv(index=False),
        "sample_reviews.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Review Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

        except Exception as error:

            st.error(f"Unable to read CSV: {error}")
            st.stop()

        if uploaded_df.empty:

            st.warning("The uploaded CSV is empty.")
            st.stop()

        st.subheader("Dataset Preview")

        st.dataframe(
            uploaded_df.head(20),
            use_container_width=True
        )

        st.write(
            f"Total uploaded rows: {len(uploaded_df):,}"
        )

        review_column = st.selectbox(
            "Select the column containing reviews",
            uploaded_df.columns.tolist()
        )

        selected_model = st.selectbox(
            "Select Model",
            [
                "Best Model",
                "Naive Bayes",
                "Logistic Regression"
            ]
        )

        if st.button("Analyze Uploaded Reviews"):

            if len(uploaded_df) > 10000:

                st.warning(
                    "Please upload a maximum of "
                    "10,000 reviews per batch."
                )

            else:

                with st.spinner(
                    "Analyzing customer reviews..."
                ):

                    results = batch_predict(
                        uploaded_df[review_column],
                        selected_model
                    )

                    combined = pd.concat(
                        [
                            uploaded_df.reset_index(drop=True),
                            results.add_prefix("AI_")
                        ],
                        axis=1
                    )

                    st.session_state["batch_results"] = combined

    if "batch_results" in st.session_state:

        combined = st.session_state["batch_results"]

        if "AI_sentiment" not in combined.columns:

            combined["AI_sentiment"] = None

        valid = combined[
            combined["AI_sentiment"].isin(
                ["Positive", "Negative"]
            )
        ]

        positive = int(
            (valid["AI_sentiment"] == "Positive").sum()
        )

        negative = int(
            (valid["AI_sentiment"] == "Negative").sum()
        )

        st.subheader("Latest Batch Results")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", len(combined))
        c2.metric("Positive", positive)
        c3.metric("Negative", negative)
        c4.metric("Unclassified", len(combined) - len(valid))

        if len(valid):

            fig = px.pie(
                names=["Positive", "Negative"],
                values=[positive, negative],
                color=["Positive", "Negative"],
                color_discrete_map=SENTIMENT_COLORS,
                hole=0.6
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        st.dataframe(
            combined,
            use_container_width=True
        )

        st.download_button(
            "Download Complete Analysis",
            combined.to_csv(index=False),
            "sentiment_analysis_results.csv",
            "text/csv"
        )


# ==========================================
# PAGE 4: WORD EXPLORER
# ==========================================

elif page == "Word Explorer":

    page_header(
        "Word Explorer",
        "Discover the most frequently occurring "
        "words in customer reviews."
    )

    top_n = st.slider(
        "Number of frequent words",
        min_value=5,
        max_value=50,
        value=15
    )

    positive_words = get_positive_words(df, top_n)
    negative_words = get_negative_words(df, top_n)

    left, right = st.columns(2)

    with left:

        st.subheader("Positive Review Words")

        fig = px.bar(
            positive_words.sort_values("Frequency"),
            x="Frequency",
            y="Word",
            orientation="h",
            color_discrete_sequence=[POSITIVE_COLOR]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.subheader("Negative Review Words")

        fig = px.bar(
            negative_words.sort_values("Frequency"),
            x="Frequency",
            y="Word",
            orientation="h",
            color_discrete_sequence=[NEGATIVE_COLOR]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.divider()

    st.subheader("Sentiment Word Clouds")

    left, right = st.columns(2)

    for column, sentiment, color in [
        (left, "Positive", "Greens"),
        (right, "Negative", "Reds")
    ]:

        with column:

            st.write(f"**{sentiment} Reviews**")

            words = (
                get_positive_words(df, 150)
                if sentiment == "Positive"
                else get_negative_words(df, 150)
            )

            frequencies = dict(
                zip(words["Word"], words["Frequency"])
            )

            if frequencies:

                cloud = WordCloud(
                    width=800,
                    height=400,
                    background_color="#0F172A",
                    colormap=color,
                    max_words=150,
                    random_state=42
                ).generate_from_frequencies(
                    frequencies
                )

                fig, ax = plt.subplots(
                    figsize=(10, 5)
                )

                fig.patch.set_facecolor("#0F172A")

                ax.imshow(
                    cloud,
                    interpolation="bilinear"
                )

                ax.axis("off")

                st.pyplot(fig)

                plt.close(fig)

    st.caption(
        "Words are stemmed during preprocessing. "
        "Frequent words are not necessarily "
        "positive or negative by themselves."
    )

    st.divider()

    st.subheader("Word Frequency Tables")

    left, right = st.columns(2)

    left.dataframe(
        positive_words,
        use_container_width=True,
        hide_index=True
    )

    right.dataframe(
        negative_words,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    page_header(
        "Machine Learning Performance",
        "Compare Naive Bayes and Logistic Regression "
        "using measured evaluation metrics."
    )

    comparison = load_model_comparison()

    best_name = get_best_model()["best_model"]

    best = comparison[
        comparison["Model"] == best_name
    ].iloc[0]

    st.success(
        f"Best-performing model: {best_name} "
        f"(selected using Macro F1-score)"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{best['Accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Weighted Precision",
        f"{best['Precision'] * 100:.2f}%"
    )

    c3.metric(
        "Weighted F1",
        f"{best['F1_Score'] * 100:.2f}%"
    )

    c4.metric(
        "Macro F1",
        f"{best['Macro_F1'] * 100:.2f}%"
    )

    st.divider()

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "Macro_F1"
    ]

    chart_df = comparison.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    chart_df["Score"] *= 100

    fig = px.bar(
        chart_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".1f",
        color_discrete_sequence=[
            "#818CF8",
            "#10B981"
        ]
    )

    fig.update_yaxes(range=[0, 105])

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("Performance Comparison Table")

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Confusion Matrices")

    left, right = st.columns(2)

    for column, model in [
        (left, "Naive Bayes"),
        (right, "Logistic Regression")
    ]:

        with column:

            matrix = get_confusion_matrix(model)

            fig = go.Figure(
                data=go.Heatmap(
                    z=matrix,
                    x=["Negative", "Positive"],
                    y=["Negative", "Positive"],
                    colorscale="Blues",
                    text=matrix,
                    texttemplate="%{text}",
                    showscale=False
                )
            )

            fig.update_layout(
                title=model,
                xaxis_title="Predicted Sentiment",
                yaxis_title="Actual Sentiment"
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

    st.divider()

    st.subheader("Classification Report")

    selected = st.selectbox(
        "Choose Model",
        [
            "Naive Bayes",
            "Logistic Regression"
        ]
    )

    report = get_classification_report(selected)

    st.dataframe(
        report.round(4),
        use_container_width=True
    )

    st.subheader("Training Time Comparison")

    fig = px.bar(
        comparison,
        x="Model",
        y="Training_Time",
        color="Model",
        text_auto=".3f",
        color_discrete_sequence=[
            "#818CF8",
            "#10B981"
        ]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.download_button(
        "Download Model Performance Report",
        comparison.to_csv(index=False),
        "model_performance.csv",
        "text/csv"
    )


# ==========================================
# PAGE 6: PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    page_header(
        "Prediction History",
        "Manage, search and download "
        "previous sentiment predictions."
    )

    history_stats = get_history_statistics()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Predictions",
        history_stats["total"]
    )

    c2.metric(
        "Positive",
        history_stats["positive"]
    )

    c3.metric(
        "Negative",
        history_stats["negative"]
    )

    c4.metric(
        "Average Confidence",
        f"{history_stats['average_confidence']:.2f}%"
    )

    st.divider()

    keyword = st.text_input(
        "Search Prediction History",
        placeholder="Search product, review or sentiment"
    )

    if keyword:

        history = search_predictions(keyword)

    else:

        history = get_prediction_history()

    if history.empty:

        st.info("No matching predictions found.")

    else:

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction History",
            history.to_csv(index=False),
            "prediction_history.csv",
            "text/csv"
        )

        st.divider()

        st.subheader("Manage Predictions")

        selected_id = st.selectbox(
            "Select Prediction ID to Delete",
            history["id"].tolist()
        )

        if st.button("Delete Selected Prediction"):

            delete_prediction(int(selected_id))

            st.rerun()

    if history_stats["total"] > 0:

        st.divider()

        confirm = st.checkbox(
            "I confirm that I want to delete "
            "all saved predictions."
        )

        if st.button(
            "Clear All History",
            disabled=not confirm
        ):

            clear_history()

            st.session_state.pop(
                "last_prediction", None
            )

            st.rerun()


# FOOTER

st.divider()

st.caption(
    "ReviewSense | Product Review Sentiment Analysis "
    "| Powered by NLP and Machine Learning"
)
