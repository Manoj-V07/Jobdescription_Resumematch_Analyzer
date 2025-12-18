#!/usr/bin/env python
# coding: utf-8

# # AI Resume Matcher — Train TF-IDF Model
# 
# This notebook trains a TF-IDF vectorizer on the resume dataset and saves it for use in similarity matching.
# 
# **Steps:**
# 1. Install required dependencies
# 2. Load the resume dataset
# 3. Define text preprocessing functions
# 4. Apply preprocessing to all resumes
# 5. Train TF-IDF Vectorizer (max_features=5000, ngram_range=(1,2))
# 6. Save the trained model
# 7. Display model statistics and sample outputs

# ## Step 1 – Install Dependencies
# 
# Install all required Python packages for NLP and machine learning.

# In[ ]:


# Install required packages (run once in Colab or local environment)
get_ipython().system('pip install -q pandas numpy scikit-learn nltk joblib python-docx PyPDF2 matplotlib seaborn')

print("✅ All dependencies installed successfully!")


# ## Step 2 – Import Libraries and Download NLTK Resources
# 
# Import all necessary libraries and download required NLTK data.

# In[ ]:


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
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

print("✅ Libraries imported and NLTK resources downloaded!")


# ## Step 3 – Load Resume Dataset
# 
# Load the `UpdatedResumeDataSet.csv` file and inspect its structure.

# In[ ]:


# Load dataset
dataset_path = 'dataset/UpdatedResumeDataSet.csv'

if os.path.exists(dataset_path):
    df = pd.read_csv(dataset_path)
    print(f"✅ Dataset loaded successfully!")
    print(f"📊 Total resumes: {len(df)}")
    print(f"\n📋 Columns: {list(df.columns)}")
    print(f"\n🔍 First few rows:")
    display(df.head())
else:
    print(f"❌ Dataset not found at {dataset_path}")
    print("Please ensure 'UpdatedResumeDataSet.csv' is in the 'dataset/' folder")


# ## Step 4 – Define Text Preprocessing Function
# 
# Create a comprehensive preprocessing pipeline:
# - Convert to lowercase
# - Remove URLs, HTML tags, emails
# - Remove punctuation and numbers
# - Remove stopwords
# - Lemmatize tokens

# In[ ]:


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


# ## Step 5 – Apply Preprocessing to Dataset
# 
# Apply the preprocessing function to all resumes and show before/after examples.

# In[ ]:


# Detect the resume text column
resume_columns = [col for col in df.columns if 'resume' in col.lower() or 'text' in col.lower()]

if resume_columns:
    text_column = resume_columns[0]
    print(f"📝 Using column: '{text_column}'")
else:
    # Fallback to second column if no obvious match
    text_column = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    print(f"⚠️ Auto-detected column: '{text_column}'")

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


# ## Step 6 – Train TF-IDF Vectorizer
# 
# Train TF-IDF with the following parameters:
# - **max_features**: 5000 (top 5000 most important features)
# - **ngram_range**: (1, 2) (unigrams and bigrams)
# - **analyzer**: 'word'

# In[ ]:


# Initialize TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    analyzer='word',
    min_df=2,
    max_df=0.8
)

# Train the vectorizer
print("⏳ Training TF-IDF Vectorizer...")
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
print(f"Matrix sparsity: {(1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])) * 100:.2f}%")
print("="*80)


# ## Step 7 – Display Sample Feature Names
# 
# Show the top TF-IDF features (terms) learned by the model.

# In[ ]:


# Get feature names
feature_names = tfidf_vectorizer.get_feature_names_out()

print("🔤 Sample TF-IDF Features (first 50):")
print("-" * 80)
for i in range(min(50, len(feature_names))):
    if i % 5 == 0:
        print()
    print(f"{feature_names[i]:20}", end=" ")
print("\n" + "-" * 80)

# Show some bigrams
bigrams = [f for f in feature_names if ' ' in f]
print(f"\n📝 Sample Bigrams (first 20 out of {len(bigrams)}):")
print("-" * 80)
for i, bigram in enumerate(bigrams[:20]):
    print(f"{i+1:2}. {bigram}")
print("-" * 80)


# ## Step 8 – Display Sample TF-IDF Vectors
# 
# Show the TF-IDF representation for the first few resumes.

# In[ ]:


# Show TF-IDF vectors for first 3 documents
print("📊 Sample TF-IDF Vectors:")
print("="*80)

for idx in range(min(3, tfidf_matrix.shape[0])):
    # Get non-zero elements for this document
    vector = tfidf_matrix[idx]
    non_zero_indices = vector.nonzero()[1]
    
    print(f"\n📄 Resume {idx + 1}:")
    print(f"   Non-zero features: {len(non_zero_indices)}")
    
    # Get top 10 terms by TF-IDF score
    scores = [(feature_names[i], vector[0, i]) for i in non_zero_indices]
    scores.sort(key=lambda x: x[1], reverse=True)
    
    print(f"   Top 10 terms:")
    for term, score in scores[:10]:
        print(f"      {term:25} → {score:.4f}")
    print("-"*80)

print("="*80)


# ## Step 9 – Save the Trained Model
# 
# Save the TF-IDF vectorizer to disk for use in other notebooks and the Streamlit app.

# In[ ]:


# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Save using joblib (recommended for scikit-learn models)
model_path = 'models/tfidf_vectorizer.pkl'
joblib.dump(tfidf_vectorizer, model_path)

print(f"✅ Model saved successfully at: {model_path}")
print(f"📦 File size: {os.path.getsize(model_path) / 1024:.2f} KB")

# Also save using pickle as backup
pickle_path = 'models/tfidf_vectorizer_pickle.pkl'
with open(pickle_path, 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

print(f"✅ Backup saved at: {pickle_path}")
print("\n🎉 Training complete! The model is ready for use in resume matching.")

