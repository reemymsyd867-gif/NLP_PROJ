import pandas as pd

# Load dataset
df = pd.read_csv("dataset/arabic_sentiment_reviews.csv")

# Display first five rows
print(df.head())

# Display dataset shape
print("Dataset shape:", df.shape)

# Display column names
print("Columns:", df.columns.tolist())

# Display missing values
print(df.isnull().sum())

# Display sentiment distribution
print(df["label"].value_counts())

# # Check duplicated reviews
# print("Duplicated reviews:", df.duplicated(subset=["content"]).sum())

# # Check duplicated rows
# print("Duplicated rows:", df.duplicated().sum())

import os
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from preprocess import clean_arabic_text


# Remove missing values
df = df.dropna(subset=["content", "label"])

# Remove duplicate reviews
df = df.drop_duplicates(subset=["content"])

# Prepare features and labels
X = df["content"].astype(str)
y = df["label"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build the model pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        preprocessor=clean_arabic_text,
        max_features=20000,
        ngram_range=(1, 2)
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train the model
print("Training started...")

model.fit(X_train, y_train)

print("Training completed!")

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)

print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")

# Save evaluation results
results = {
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "classes": [str(c) for c in model.classes_]
}

with open("models/metrics.json", "w") as file:
    json.dump(results, file, indent=4)

print("Model and evaluation results saved!")