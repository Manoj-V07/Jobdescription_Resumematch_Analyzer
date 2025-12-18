"""
AI Resume Matcher — Train TF-IDF Model
Standalone Python script to train TF-IDF vectorizer on resume dataset
"""

import os
import re
import string
import pandas as pd
import numpy as np
import pickle
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download NLTK resources
print("⏳ Downloading NLTK resources...")
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
print("✅ NLTK resources downloaded!")

# Load dataset
print("\n⏳ Loading dataset...")
dataset_path = 'dataset/UpdatedResumeDataSet.csv'

if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)
    print(f"✅ Dataset loaded successfully!")
    print(f"📊 Total resumes: {len(df)}")
    print(f"📋 Columns: {list(df.columns)}")
else:
    print(f"❌ Dataset not found at {dataset_path}")
    print("Please ensure 'UpdatedResumeDataSet.csv' is in the 'dataset/' folder")
    exit(1)

# Initialize preprocessing tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Comprehensive text preprocessing pipeline.
    
    Args:
        text (str): Raw text input
    
    Returns:
        str: Cleaned and preprocessed text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords and short tokens
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    # Lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    # Join back to string
    cleaned_text = ' '.join(tokens)
    
    return cleaned_text

print("✅ Preprocessing function defined!")

# Detect the resume text column
resume_columns = [col for col in df.columns if 'resume' in col.lower() or 'text' in col.lower()]

if resume_columns:
    text_column = resume_columns[0]
    print(f"\n📝 Using column: '{text_column}'")
else:
    # Fallback to second column if no obvious match
    text_column = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    print(f"\n⚠️ Auto-detected column: '{text_column}'")

# Apply preprocessing
print("\n⏳ Preprocessing all resumes...")
df['cleaned_resume'] = df[text_column].fillna('').astype(str).apply(preprocess_text)
print("✅ Preprocessing complete!")

# Show before/after examples
print("\n" + "="*80)
print("📊 PREPROCESSING EXAMPLES")
print("="*80)

for i in range(min(2, len(df))):
    print(f"\n--- Example {i+1} ---")
    print(f"ORIGINAL (first 300 chars):\n{df[text_column].iloc[i][:300]}...")
    print(f"\nCLEANED (first 300 chars):\n{df['cleaned_resume'].iloc[i][:300]}...")
    print(f"\nToken count: {len(df['cleaned_resume'].iloc[i].split())}")
    print("-"*80)

# Train TF-IDF Vectorizer
print("\n⏳ Training TF-IDF Vectorizer...")
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    analyzer='word',
    min_df=2,
    max_df=0.8
)

# Train the vectorizer
tfidf_matrix = tfidf_vectorizer.fit_transform(df['cleaned_resume'])
print("✅ TF-IDF Vectorizer trained successfully!")

# Display statistics
print("\n" + "="*80)
print("📊 TF-IDF MODEL STATISTICS")
print("="*80)
print(f"Total vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")
print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
print(f"  - Number of documents: {tfidf_matrix.shape[0]}")
print(f"  - Number of features: {tfidf_matrix.shape[1]}")
print(f"Average tokens per resume: {df['cleaned_resume'].apply(lambda x: len(x.split())).mean():.0f}")

# Show top features
print("\n📌 Top 20 Most Important Features:")
feature_names = np.array(tfidf_vectorizer.get_feature_names_out())
top_indices = np.argsort(tfidf_vectorizer.idf_)[-20:]
print(", ".join(feature_names[top_indices[::-1]]))

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Save the trained model
model_path = 'models/tfidf_vectorizer.pkl'
print(f"\n⏳ Saving model to {model_path}...")
joblib.dump(tfidf_vectorizer, model_path)
print(f"✅ Model saved successfully to {model_path}!")

# Also save as pickle for compatibility
pickle.dump(tfidf_vectorizer, open(model_path.replace('.pkl', '_backup.pkl'), 'wb'))

print("\n" + "="*80)
print("🎉 TRAINING COMPLETE!")
print("="*80)
print(f"✅ Model ready for similarity matching")
print(f"📦 Model file: {model_path}")
print(f"📊 Dataset: {len(df)} resumes processed")
print("\nNext step: Run 'streamlit run app.py' to launch the web interface")
