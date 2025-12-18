"""
AI Resume Matcher - Utils and Similarity Demo
This script demonstrates all the helper functions step-by-step for presentation.
"""

import os
import re
import codecs
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# PDF and DOCX libraries
from PyPDF2 import PdfReader
from docx import Document

print("="*80)
print("🎓 AI RESUME MATCHER - UTILITIES & SIMILARITY FUNCTIONS DEMO")
print("="*80)

# ============================================================================
# STEP 1: Download NLTK Resources
# ============================================================================
print("\n📚 STEP 1: Downloading NLTK Resources...")
print("-"*80)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
print("✅ NLTK resources downloaded successfully!")

# ============================================================================
# STEP 2: Define Text Preprocessing Function
# ============================================================================
print("\n🔧 STEP 2: Defining Text Preprocessing Function...")
print("-"*80)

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

print("✅ preprocess_text() function defined!")

# ============================================================================
# STEP 3: Define File Extraction Functions
# ============================================================================
print("\n📄 STEP 3: Defining File Extraction Functions...")
print("-"*80)

def extract_text_from_pdf(file_path):
    """Extract text from PDF file."""
    try:
        reader = PdfReader(file_path)
        text = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
        return '\n'.join(text)
    except Exception as e:
        print(f"Error extracting PDF: {e}")
        return ""

def extract_text_from_docx(file_path):
    """Extract text from DOCX file."""
    try:
        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs]
        return '\n'.join(paragraphs)
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""

def extract_text_from_txt(file_path):
    """Extract text from TXT file with encoding fallback."""
    try:
        with codecs.open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except Exception:
        try:
            with open(file_path, 'r', errors='ignore') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading TXT: {e}")
            return ""

def extract_text_from_file(file_path):
    """Auto-detect file type and extract text."""
    ext = file_path.split('.')[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(file_path)
    elif ext in ['docx', 'doc']:
        return extract_text_from_docx(file_path)
    elif ext == 'txt':
        return extract_text_from_txt(file_path)
    else:
        print(f"Unsupported file type: {ext}")
        return ""

print("✅ File extraction functions defined!")
print("   - extract_text_from_pdf()")
print("   - extract_text_from_docx()")
print("   - extract_text_from_txt()")
print("   - extract_text_from_file()")

# ============================================================================
# STEP 4: Define Similarity Calculation Functions
# ============================================================================
print("\n📊 STEP 4: Defining Similarity Calculation Functions...")
print("-"*80)

def calculate_similarity(job_description, resumes_list, vectorizer_path='models/tfidf_vectorizer.pkl'):
    """
    Calculate cosine similarity between job description and resumes.
    """
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f'TF-IDF vectorizer not found at {vectorizer_path}')
    
    # Load vectorizer
    tfidf = joblib.load(vectorizer_path)
    
    # Preprocess
    job_clean = preprocess_text(job_description)
    resumes_clean = [preprocess_text(r) for r in resumes_list]
    
    # Vectorize
    job_vec = tfidf.transform([job_clean])
    resume_mat = tfidf.transform(resumes_clean)
    
    # Cosine similarity
    sims = cosine_similarity(job_vec, resume_mat)[0]
    
    return sims

def rank_candidates(similarity_scores, names=None):
    """
    Rank candidates by similarity score.
    """
    if names is None:
        names = [f'Resume_{i+1}' for i in range(len(similarity_scores))]
    
    # Create pairs and sort
    pairs = list(zip(names, similarity_scores))
    pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)
    
    # Create DataFrame
    df = pd.DataFrame(pairs_sorted, columns=['Resume Name', 'Similarity Score'])
    df['Similarity (%)'] = (df['Similarity Score'] * 100).round(2)
    df['Rank'] = range(1, len(df) + 1)
    
    # Reorder columns
    df = df[['Rank', 'Resume Name', 'Similarity (%)', 'Similarity Score']]
    
    return df

print("✅ Similarity calculation functions defined!")
print("   - calculate_similarity()")
print("   - rank_candidates()")

# ============================================================================
# STEP 5: Test Functions with Sample Data
# ============================================================================
print("\n🧪 STEP 5: Testing Functions with Sample Data...")
print("="*80)

# Sample data
sample_job = "Looking for a Python developer with experience in machine learning, NLP, and data science."
sample_resumes = [
    "Experienced Python developer with expertise in ML, NLP, and TensorFlow. 5 years in data science.",
    "Marketing professional with content creation and social media management skills.",
    "Data scientist proficient in Python, scikit-learn, pandas, and statistical analysis."
]

print(f"\n📝 JOB DESCRIPTION:")
print(f"{sample_job}")

print(f"\n🔧 CLEANED JOB DESCRIPTION:")
cleaned_job = preprocess_text(sample_job)
print(f"{cleaned_job}")

print(f"\n" + "="*80)
print("📄 SAMPLE RESUMES:")
for i, resume in enumerate(sample_resumes, 1):
    print(f"\n--- Resume {i} ---")
    print(f"ORIGINAL: {resume}")
    print(f"CLEANED:  {preprocess_text(resume)}")
    print("-"*80)

# Calculate similarity (only if model exists)
if os.path.exists('models/tfidf_vectorizer.pkl'):
    print("\n" + "="*80)
    print("📊 CALCULATING SIMILARITY SCORES...")
    print("="*80)
    
    scores = calculate_similarity(sample_job, sample_resumes)
    leaderboard = rank_candidates(scores, names=['Alice - Resume 1', 'Bob - Resume 2', 'Charlie - Resume 3'])
    
    print(f"\n🏆 LEADERBOARD:")
    print("-"*80)
    print(leaderboard.to_string(index=False))
    print("-"*80)
    
    print(f"\n📈 ANALYSIS:")
    print(f"   Best Match:    {leaderboard.iloc[0]['Resume Name']} ({leaderboard.iloc[0]['Similarity (%)']}%)")
    print(f"   Average Score: {leaderboard['Similarity (%)'].mean():.2f}%")
    print(f"   Median Score:  {leaderboard['Similarity (%)'].median():.2f}%")
else:
    print("\n⚠️ TF-IDF model not found. Please run train_tfidf_model.ipynb first.")

# ============================================================================
# STEP 6: Summary
# ============================================================================
print("\n" + "="*80)
print("✅ DEMO COMPLETE!")
print("="*80)
print("\n📦 All helper functions are available in resume_utils.py")
print("\nTo use in other scripts, import like this:")
print("-"*80)
print("from resume_utils import (")
print("    preprocess_text,")
print("    extract_text_from_pdf,")
print("    extract_text_from_docx,")
print("    extract_text_from_txt,")
print("    extract_text_from_file,")
print("    calculate_similarity,")
print("    rank_candidates")
print(")")
print("="*80)
print("\n🎉 Ready for presentation!")
