
# ReviewSense – Product Review Sentiment Analysis

ReviewSense is an interactive machine learning web application that analyzes customer product reviews and classifies them as positive or negative using Natural Language Processing (NLP).

The application provides sentiment prediction, customer review analytics, model performance comparison, batch analysis, word clouds, and prediction history management through an interactive Streamlit dashboard.

## Project Objectives

- Automatically identify customer sentiments from product reviews.
- Understand customer satisfaction and dissatisfaction.
- Compare different machine learning classification algorithms.
- Visualize customer review patterns and frequently occurring words.
- Support individual and batch sentiment prediction.
- Store and manage prediction history using SQLite.

## Features

### Interactive Dashboard
- Total review statistics
- Positive and negative review distribution
- Customer rating distribution
- Average product rating
- Review searching and filtering
- Downloadable review reports

### Sentiment Analyzer
- Product name and customer review input
- Real-time sentiment prediction
- Positive and negative probability scores
- Model confidence score
- Machine learning model selection
- Original and preprocessed text comparison

### Batch Analysis
- CSV file upload
- Automatic analysis of multiple reviews
- Custom review column selection
- Sentiment distribution visualization
- Downloadable prediction results

### Word Explorer
- Positive and negative word clouds
- Word frequency analysis
- Interactive horizontal bar charts
- Custom frequent-word selection

### Model Performance
- Accuracy comparison
- Precision and recall
- Weighted and Macro F1-score
- Confusion matrices
- Classification reports
- Training time comparison

### Prediction History
- SQLite database integration
- Search previous predictions
- Download prediction history
- Delete individual predictions
- Clear prediction history

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application development |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning algorithms |
| NLTK | Natural language processing |
| Plotly | Interactive data visualization |
| Matplotlib | Statistical visualization |
| WordCloud | Word cloud generation |
| SQLite | Prediction history storage |
| Joblib | Model serialization |
| Git and GitHub | Version control |

## Dataset

The project uses the Amazon Fine Food Reviews dataset.

Dataset source:
https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

- Original dataset: 568,454 reviews
- Processed sample: 50,000 reviews
- Training data: 40,000 reviews
- Testing data: 10,000 reviews
- Train-test split: 80:20

### Sentiment Labeling

| Rating | Sentiment |
|---|---|
| 1 Star | Negative |
| 2 Stars | Negative |
| 3 Stars | Neutral – Excluded |
| 4 Stars | Positive |
| 5 Stars | Positive |

Neutral reviews are excluded because the project implements binary sentiment classification.

## System Architecture

```mermaid
flowchart TD
    A[Amazon Review Dataset] --> B[Data Preprocessing]
    B --> C[Cleaned Reviews]
    C --> D[Train-Test Split]
    D --> E[TF-IDF Feature Extraction]
    E --> F[Naive Bayes]
    E --> G[Logistic Regression]
    F --> H[Model Evaluation]
    G --> H
    H --> I[Best Model Selection]
    I --> J[Saved Machine Learning Model]
    K[User Review] --> L[Text Preprocessing]
    L --> M[TF-IDF Transformation]
    M --> J
    J --> N[Sentiment Prediction]
    N --> O[Streamlit Dashboard]
    N --> P[SQLite Database]
```

## Methodology

### 1. Data Preprocessing

The raw customer reviews are cleaned using NLP techniques.

- Removal of missing values
- Duplicate review removal
- Lowercase conversion
- HTML tag removal
- URL removal
- Special character removal
- Stopword removal with negation preservation
- Porter stemming
- Sentiment label generation

### 2. Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) converts textual reviews into numerical feature vectors.

The vectorizer uses:

- Maximum features: 20,000
- Unigrams and bigrams
- Minimum document frequency: 2
- Sublinear term frequency scaling

The vectorizer is fitted only on training data to prevent data leakage.

### 3. Machine Learning Algorithms

#### Multinomial Naive Bayes

A probabilistic classification algorithm based on Bayes' theorem.

It calculates the probability of a review belonging to a particular sentiment class based on its textual features.

#### Logistic Regression

A supervised machine learning algorithm that estimates the probability of a review belonging to a sentiment class.

Class balancing is applied to improve classification performance on the imbalanced dataset.

### 4. Model Evaluation

The models are evaluated using:

- Accuracy
- Weighted Precision
- Weighted Recall
- Weighted F1-score
- Macro F1-score
- Confusion Matrix
- Training Time

## Experimental Results

| Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 89.61% | 90.75% |
| Weighted Precision | 89.81% | 92.12% |
| Weighted Recall | 89.61% | 90.75% |
| Weighted F1-score | 87.68% | 91.20% |
| Macro F1-score | 73.52% | 84.27% |
| Training Time | 0.21 sec | 1.37 sec |

### Best Performing Model

**Logistic Regression**

Logistic Regression achieved the highest accuracy of 90.75% and Macro F1-score of 84.27%.

Macro F1-score was prioritized because the dataset contains an unequal distribution of positive and negative reviews.

Logistic Regression achieved better classification performance than Naive Bayes in this experiment.

## Model Evaluation Visualizations

### Model Performance Comparison

![Model Comparison](assets/model_comparison.png)

### Naive Bayes Confusion Matrix

![Naive Bayes](assets/naive_bayes_confusion_matrix.png)

### Logistic Regression Confusion Matrix

![Logistic Regression](assets/logistic_regression_confusion_matrix.png)

## Project Structure

```text
Product-Review-Sentiment-Analysis/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── model_comparison.png
│   ├── naive_bayes_confusion_matrix.png
│   └── logistic_regression_confusion_matrix.png
│
├── data/
│   ├── Reviews.csv
│   ├── processed_reviews.csv
│   └── reviews.db
│
├── models/
│   ├── tfidf_vectorizer.joblib
│   ├── naive_bayes.joblib
│   ├── logistic_regression.joblib
│   ├── model_comparison.csv
│   ├── evaluation_results.json
│   └── best_model.json
│
├── app.py
├── preprocessing.py
├── analysis.py
├── train_model.py
├── evaluation.py
├── predictor.py
├── database.py
├── requirements.txt
├── .gitignore
└── README.md
```

The data directory and trained model files are generated locally and may not be included in the GitHub repository.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Product-Review-Sentiment-Analysis.git
cd Product-Review-Sentiment-Analysis
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the Amazon Fine Food Reviews dataset from Kaggle.

Create the data directory if it does not exist:

```bash
mkdir data
```

Extract and place the dataset at:

```text
data/Reviews.csv
```

### 5. Preprocess the Dataset

```bash
python preprocessing.py
```

### 6. Perform Exploratory Data Analysis

```bash
python analysis.py
```

### 7. Train Machine Learning Models

```bash
python train_model.py
```

### 8. Generate Evaluation Reports

```bash
python evaluation.py
```

### 9. Initialize the Database

```bash
python database.py
```

### 10. Launch the Web Application

```bash
python -m streamlit run app.py
```

Open the local URL in your browser:

http://localhost:8501

## Sample Predictions

| Customer Review | Expected Sentiment |
|---|---|
| Excellent quality and amazing taste. | Positive |
| Terrible product and waste of money. | Negative |
| Very fresh and worth the price. | Positive |
| Damaged packaging and poor quality. | Negative |

## Concepts Implemented

### Machine Learning
- Supervised learning
- Binary classification
- Probabilistic classification
- Feature extraction
- Model evaluation
- Class imbalance handling

### Natural Language Processing
- Text normalization
- Tokenization
- Stopword removal
- Stemming
- TF-IDF
- N-grams
- Sentiment classification

### Database Management
- SQL queries
- CRUD operations
- Primary keys
- Database searching
- Persistent storage

### Data Analytics
- Exploratory data analysis
- Statistical analysis
- Frequency analysis
- Interactive visualization
- Comparative analysis

## Applications

- E-commerce customer feedback analysis
- Product quality monitoring
- Customer satisfaction assessment
- Brand reputation monitoring
- Market research
- Business intelligence
- Customer experience management

## Limitations

- Supports only positive and negative sentiment.
- Neutral and mixed reviews may be misclassified.
- Sarcasm and complex contextual expressions are difficult to identify.
- The model is primarily trained on English food product reviews.
- Model confidence does not guarantee prediction correctness.
- Model selection and evaluation use the same test results. A separate validation set would provide a more rigorous evaluation.

## Future Enhancements

- Neutral sentiment classification
- Aspect-based sentiment analysis
- BERT and transformer-based models
- Multilingual review analysis
- Real-time e-commerce review integration
- Product-specific sentiment comparison
- Explainable AI using SHAP or LIME
- Cloud deployment
- User authentication
- Automated business intelligence reports

## Conclusion

ReviewSense demonstrates how Natural Language Processing and Machine Learning can transform unstructured customer reviews into meaningful business insights.

The project combines sentiment classification, data visualization, model evaluation, and database management within a single interactive web application.

Logistic Regression achieved the best performance among the evaluated models, making it the preferred classifier for the current implementation.

---

Developed as a Machine Learning and Data Analytics Project.
