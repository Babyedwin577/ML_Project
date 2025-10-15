import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Read CSV in chunks
print("🔄 Reading CSV in chunks and combining...")
chunks = pd.read_csv("data/EmotionDetection.csv", chunksize=100000)
df = pd.concat(chunks)
print(f"✅ Loaded {len(df)} rows")

# Features and labels
X = df['text']
y = df['Emotion']

# Vectorize text
vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(X)

# Train model
print("🚀 Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_vec, y)
print("✅ Training completed!")

# Save model & vectorizer
joblib.dump(model, "emotion_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("💾 Model and vectorizer saved!")

