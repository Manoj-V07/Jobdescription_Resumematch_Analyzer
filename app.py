"""
AI Resume Matcher - Streamlit Web Application
==============================================
A browser-based UI for matching resumes to job descriptions using TF-IDF + Cosine Similarity.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

# Import helper functions
from resume_utils import (
    extract_text_from_file,
    preprocess_text,
    calculate_similarity,
    rank_candidates
)

# Page configuration
st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .top-match {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🎯 AI Resume Matcher</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Match resumes to job descriptions using TF-IDF + Cosine Similarity</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("📋 Instructions")
    st.markdown("""
    1. **Upload Job Description** (PDF, DOCX, or TXT)
    2. **Upload Resumes** (2-10 files)
    3. Click **Analyze Match** to see results
    4. Download results as CSV
    
    ---
    
    ### 🔧 Model Info
    - **Algorithm**: TF-IDF + Cosine Similarity
    - **Features**: 5000 (1-2 grams)
    - **Preprocessing**: Lemmatization, stopword removal
    """)
    
    st.markdown("---")
    st.markdown("Made with ❤️ using Streamlit")

# Check if model exists
model_path = 'models/tfidf_vectorizer.pkl'
if not os.path.exists(model_path):
    st.error(f"⚠️ Model not found at `{model_path}`. Please run `train_tfidf_model.ipynb` first!")
    st.stop()

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Job Description")
    jd_option = st.radio("Input method:", ["Upload file", "Paste text"])
    
    job_text = ""
    if jd_option == "Upload file":
        jd_file = st.file_uploader("Upload job description", type=['pdf', 'docx', 'txt'], key="jd")
        if jd_file:
            # Save temporarily
            with open("temp_jd.tmp", "wb") as f:
                f.write(jd_file.read())
            
            # Rename with correct extension
            ext = jd_file.name.split('.')[-1]
            os.rename("temp_jd.tmp", f"temp_jd.{ext}")
            
            job_text = extract_text_from_file(f"temp_jd.{ext}")
            st.success(f"✅ Extracted {len(job_text)} characters")
            
            with st.expander("View extracted text"):
                st.text(job_text[:500] + "..." if len(job_text) > 500 else job_text)
    else:
        job_text = st.text_area("Paste job description here:", height=200, 
                                placeholder="Enter the job description text...")

with col2:
    st.subheader("📄 Resumes")
    resume_files = st.file_uploader(
        "Upload resumes (PDF, DOCX, TXT)", 
        type=['pdf', 'docx', 'txt'], 
        accept_multiple_files=True,
        key="resumes"
    )
    
    if resume_files:
        st.success(f"✅ {len(resume_files)} resume(s) uploaded")
        st.write("**Uploaded files:**")
        for rf in resume_files:
            st.write(f"- {rf.name}")

# Analyze button
st.markdown("---")
if st.button("🔍 Analyze Match", type="primary", use_container_width=True):
    if not job_text:
        st.error("❌ Please provide a job description!")
    elif not resume_files or len(resume_files) < 1:
        st.error("❌ Please upload at least one resume!")
    else:
        with st.spinner("🔄 Processing resumes..."):
            # Extract resume texts
            resume_texts = []
            resume_names = []
            
            for rf in resume_files:
                # Save temporarily
                ext = rf.name.split('.')[-1]
                temp_path = f"temp_resume_{rf.name}"
                with open(temp_path, "wb") as f:
                    f.write(rf.read())
                
                # Extract text
                text = extract_text_from_file(temp_path)
                resume_texts.append(text)
                resume_names.append(rf.name)
                
                # Cleanup
                os.remove(temp_path)
            
            # Calculate similarity
            try:
                scores = calculate_similarity(job_text, resume_texts, vectorizer_path=model_path)
                leaderboard = rank_candidates(scores, names=resume_names)
                
                # Store in session state
                st.session_state['leaderboard'] = leaderboard
                st.session_state['job_text'] = job_text
                
                st.success("✅ Analysis complete!")
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                st.stop()

# Display results
if 'leaderboard' in st.session_state:
    st.markdown("---")
    st.header("📊 Results")
    
    leaderboard = st.session_state['leaderboard']
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Resumes", len(leaderboard))
    with col2:
        st.metric("Best Match", f"{leaderboard.iloc[0]['Similarity (%)']:.1f}%")
    with col3:
        st.metric("Average Match", f"{leaderboard['Similarity (%)'].mean():.1f}%")
    with col4:
        st.metric("Median Match", f"{leaderboard['Similarity (%)'].median():.1f}%")
    
    st.markdown("---")
    
    # Top 3 cards
    st.subheader("🏆 Top 3 Matches")
    cols = st.columns(3)
    medals = ["🥇", "🥈", "🥉"]
    
    for i, (idx, row) in enumerate(leaderboard.head(3).iterrows()):
        with cols[i]:
            st.markdown(f"""
            <div class="top-match">
                <h2 style="margin:0;">{medals[i]} Rank {row['Rank']}</h2>
                <h3 style="margin:0.5rem 0;">{row['Resume Name']}</h3>
                <h1 style="margin:0;">{row['Similarity (%)']}%</h1>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Full leaderboard
    st.subheader("📋 Complete Leaderboard")
    st.dataframe(
        leaderboard[['Rank', 'Resume Name', 'Similarity (%)']],
        use_container_width=True,
        hide_index=True
    )
    
    # Visualization
    st.markdown("---")
    st.subheader("📈 Match Visualization")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Color gradient
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(leaderboard)))
    
    bars = ax.barh(
        leaderboard['Resume Name'], 
        leaderboard['Similarity (%)'],
        color=colors
    )
    
    # Add percentage labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2, 
                f'{width:.1f}%', 
                ha='left', va='center', fontweight='bold')
    
    ax.set_xlabel('Match Percentage (%)', fontsize=12)
    ax.set_title('Resume Match Scores', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Download button
    st.markdown("---")
    csv = leaderboard.to_csv(index=False)
    st.download_button(
        label="📥 Download Results (CSV)",
        data=csv,
        file_name="resume_match_results.csv",
        mime="text/csv",
        use_container_width=True
    )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; padding: 1rem;">
    <p>AI Resume Matcher | Powered by TF-IDF & Cosine Similarity</p>
    <p>For best results, ensure resumes and job descriptions are well-formatted</p>
</div>
""", unsafe_allow_html=True)

# Cleanup temporary files
for file in os.listdir('.'):
    if file.startswith('temp_'):
        try:
            os.remove(file)
        except:
            pass
