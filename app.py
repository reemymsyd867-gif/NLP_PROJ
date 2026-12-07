import streamlit as st
import joblib
import json

st.set_page_config(
    page_title="Arabic Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# Load trained model
model = joblib.load("models/sentiment_model.pkl")

# Load evaluation results
with open("models/metrics.json", "r") as file:
    metrics = json.load(file)

st.title("Arabic Sentiment Analysis")

st.write(
    "Analyze Arabic reviews using Machine Learning."
)

st.divider()

# Display model performance
st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Accuracy",
    f"{metrics['accuracy']:.2%}"
)

col2.metric(
    "Macro F1",
    f"{metrics['macro_f1']:.2%}"
)

st.divider()

# User input
st.subheader("Analyze Your Review")

review = st.text_area(
    "Enter an Arabic review:",
    placeholder="اكتب تجربتك هنا..."
)

if st.button("Analyze Sentiment"):

    if review.strip():

        # Predict sentiment
        prediction = model.predict([review])[0]

        # Get prediction probabilities
        probabilities = model.predict_proba([review])[0]

        # Get confidence
        confidence = max(probabilities)

        # Display prediction
        st.subheader("Prediction Result")

        # IMPORTANT:
        # Update these labels after verifying
        # the actual dataset label meanings.

        if str(prediction) == "1":
            st.success("Positive 😊")
        else:
            st.error("Negative 😞")

        st.write(
            f"Confidence: {confidence:.2%}"
        )

    else:
        st.warning("Please enter an Arabic review.")