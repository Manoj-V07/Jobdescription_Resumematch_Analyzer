"""
AI Resume Matcher - Utility Functions
=====================================
This module contains all helper functions for text preprocessing,
file extraction, similarity calculation, and candidate ranking.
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

# Initialize preprocessing tools
try:
    stop_words = set(stopwords.words('english'))
except:
    nltk.download('stopwords')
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


def extract_text_from_pdf(file_path):
    """
    Extract text from PDF file.
    
    Args:
        file_path (str): Path to PDF file
    
    Returns:
        str: Extracted text
    """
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
    """
    Extract text from DOCX file.
    
    Args:
        file_path (str): Path to DOCX file
    
    Returns:
        str: Extracted text
    """
    try:
        doc = Document(file_path)
        paragraphs = [p.text for p in doc.paragraphs]
        return '\n'.join(paragraphs)
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""


def extract_text_from_txt(file_path):
    """
    Extract text from TXT file with encoding fallback.
    
    Args:
        file_path (str): Path to TXT file
    
    Returns:
        str: Extracted text
    """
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
    """
    Auto-detect file type and extract text.
    
    Args:
        file_path (str): Path to file
    
    Returns:
        str: Extracted text
    """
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


def calculate_similarity(job_description, resumes_list, vectorizer_path='models/tfidf_vectorizer.pkl'):
    """
    Calculate cosine similarity between job description and resumes.
    
    Args:
        job_description (str): Job description text
        resumes_list (list): List of resume texts
        vectorizer_path (str): Path to trained TF-IDF vectorizer
    
    Returns:
        numpy.ndarray: Similarity scores for each resume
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
    
    Args:
        similarity_scores (array-like): Similarity scores
        names (list, optional): Resume names. Defaults to Resume_1, Resume_2, etc.
    
    Returns:
        pandas.DataFrame: Ranked leaderboard with Resume Name and Similarity (%)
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


if __name__ == "__main__":
    # Quick test
    print("Testing resume_utils functions...")
    
    sample_text = "Python developer with experience in machine learning and NLP."
    cleaned = preprocess_text(sample_text)
    print(f"Original: {sample_text}")
    print(f"Cleaned: {cleaned}")
    print("\n✅ All functions loaded successfully!")
