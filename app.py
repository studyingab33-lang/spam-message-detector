import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# 1. Load dataset (adjust column names if your CSV uses different headers)
df = pd.read_csv("spam.csv")
df = df.dropna(subset=["label", "message"])

# Convert labels to numeric (1 = spam, 0 = ham)
y = df["label"].str.lower().str.strip().map({"ham": 0, "spam": 1})
X = df["message"].astype(str)

# Drop any rows where label wasn't 'ham' or 'spam'
valid = y.notna()
X = X[valid]
y = y[valid].astype(int)

# 2. Split FIRST (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Fit TF-IDF ONLY on training messages, then transform both train and test
vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Train Multinomial Naive Bayes and measure test accuracy
model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)

# 5. Streamlit User Interface
st.set_page_config(page_title="Spam Message Detector", page_icon="🛡️")
st.title("🛡️ AI Spam Message Detection")
st.write("Paste any SMS or text message below to check if it is **Spam** or **Safe (Ham)**.")

user_msg = st.text_area(
    "Enter your message:",
    height=120,
    placeholder="e.g., Congratulations! You won a free prize...",
)

if st.button("Check Message"):
    if not user_msg.strip():
        st.warning("Please enter a message to analyze.")
    else:
        msg_vec = vectorizer.transform([user_msg])
        pred = model.predict(msg_vec)[0]
        probs = model.predict_proba(msg_vec)[0]
        confidence = max(probs) * 100

        if pred == 1:
            st.error(f"🚨 **SPAM DETECTED** (Confidence: {confidence:.1f}%)")
            st.info("Safety Tip: Do not click unknown links, reply, or share OTPs/personal details.")
        else:
            st.success(f"✅ **LOOKS SAFE (HAM)** (Confidence: {confidence:.1f}%)")
            st.caption("Reminder: Always stay cautious if the message comes from an unknown sender.")

st.markdown("---")
st.caption(f"Model Accuracy on test split: {acc * 100:.1f}% | Built by Class XII Team")
