import streamlit as st
import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Preprocessing tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# Stopword removal


# Lemmatization
def lemmatize_text(text):
    return " ".join([lemmatizer.lemmatize(word) for word in text.split()])

# Full preprocessing pipeline
def preprocess(text):
    text = clean_text(text)
    text = lemmatize_text(text)   # optional
    return text

# Prediction function
def predict(text):
    processed = preprocess(text)
    vec = vectorizer.transform([processed])
    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    return processed, prediction, prob

# ---------------- UI ----------------

st.set_page_config(page_title="Spam Classifier", page_icon="📧")

# Function to change background color
def set_bg(color):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {color};
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

st.title(" Email Spam Classifier")
st.write("Enter an email subject/text to check whether it is Spam or Ham.")

# Input box
user_input = st.text_area(" Enter Email Text:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text!")
    else:
        processed_text, prediction, prob = predict(user_input)

        # Show preprocessing
        st.subheader(" Preprocessing Output")
        st.write("**Cleaned Text:**")
        st.write(processed_text)

        # Prediction result
        st.subheader("Prediction Result")


        if prediction == 1:  # SPAM
            set_bg("#ff4d4d")  # red
            st.error(f" Spam ({prob[1]:.2f})")
        else:  # HAM
            set_bg("#4dff88")  # green
            st.success(f" Ham ({prob[0]:.2f})")