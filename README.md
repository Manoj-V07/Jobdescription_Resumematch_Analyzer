# 🎯 AI Resume Matcher

A complete AI-powered resume matching system using **TF-IDF + Cosine Similarity** to rank resumes against job descriptions. Built with Python, scikit-learn, and Streamlit.

## 📋 Features

✅ **Train custom TF-IDF model** on your resume dataset  
✅ **Multiple file format support**: PDF, DOCX, TXT  
✅ **Comprehensive text preprocessing**: Lemmatization, stopword removal, cleaning  
✅ **Interactive Jupyter notebooks** with step-by-step explanations  
✅ **Browser-based Streamlit UI** for easy matching  
✅ **Visualization tools** for model evaluation  
✅ **Export results** to CSV  

---

## 📁 Project Structure

```
AI_Resume_Matcher/
│
├── dataset/
│   └── UpdatedResumeDataSet.csv       # Your resume dataset (place here)
│
├── sample_data/
│   ├── sample_job_description.txt     # Sample JD
│   ├── sample_resume_1.txt            # Sample resumes
│   ├── sample_resume_2.txt
│   └── sample_resume_3.txt
│
├── models/
│   └── tfidf_vectorizer.pkl           # Trained model (auto-generated)
│
├── train_tfidf_model.ipynb            # 📓 Notebook 1: Train TF-IDF model
├── utils_and_similarity.ipynb         # 📓 Notebook 2: Helper functions
├── resume_match_demo.ipynb            # 📓 Notebook 3: Interactive demo
├── evaluation_and_visualization.ipynb # 📓 Notebook 4: Model evaluation
│
├── resume_utils.py                    # 🐍 Helper functions module
├── app.py                             # 🌐 Streamlit web application
│
├── requirements.txt                   # 📦 Python dependencies
├── README.md                          # 📖 This file
├── QUICK_START.md                     # 🚀 Fast setup guide
└── COMMANDS.md                        # 📋 Command reference
```

---

## 🚀 Quick Start

### 1️⃣ Installation

```bash
# Navigate to project directory
cd "c:\Users\MANOJ V\OneDrive\Documents\new aiml projwct"

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (if not auto-downloaded)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 2️⃣ Prepare Your Data

Place your resume dataset CSV file in the `dataset/` folder:
- Filename: `UpdatedResumeDataSet.csv`
- Required column: Any column containing resume text (auto-detected or specify manually)

### 3️⃣ Train the Model

Run the training notebook:

```bash
jupyter notebook train_tfidf_model.ipynb
```

**OR** run in Google Colab:
1. Upload `train_tfidf_model.ipynb` to Colab
2. Upload `UpdatedResumeDataSet.csv` when prompted
3. Run all cells
4. Download the generated `models/tfidf_vectorizer.pkl`

This will:
- Load and preprocess your resume dataset
- Train a TF-IDF vectorizer (5000 features, 1-2 grams)
- Save the model to `models/tfidf_vectorizer.pkl`

### 4️⃣ Run the Streamlit App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

**Using the app:**
1. Upload a job description (PDF/DOCX/TXT) or paste text
2. Upload 2-10 resumes (PDF/DOCX/TXT)
3. Click "Analyze Match"
4. View ranked results, top 3 matches, and visualizations
5. Download results as CSV

---

## 📓 Jupyter Notebooks Guide

### Notebook 1: `train_tfidf_model.ipynb`
**Purpose**: Train the TF-IDF model on your resume dataset

**Steps:**
1. Install dependencies
2. Load `UpdatedResumeDataSet.csv`
3. Preprocess text (lowercase, remove punctuation, lemmatize, remove stopwords)
4. Train TF-IDF vectorizer
5. Save model to `models/tfidf_vectorizer.pkl`
6. Display vocabulary and sample vectors

**Output**: `models/tfidf_vectorizer.pkl`

---

### Notebook 2: `utils_and_similarity.ipynb`
**Purpose**: Define and test all helper functions

**Functions defined:**
- `preprocess_text(text)` - Clean and normalize text
- `extract_text_from_pdf(file_path)` - Extract from PDF
- `extract_text_from_docx(file_path)` - Extract from DOCX
- `extract_text_from_txt(file_path)` - Extract from TXT
- `calculate_similarity(job_desc, resumes_list)` - Compute cosine similarity
- `rank_candidates(similarity_scores, names)` - Create ranked leaderboard

**Output**: All functions exported to `resume_utils.py`

---

### Notebook 3: `resume_match_demo.ipynb`
**Purpose**: Interactive demo for uploading and matching resumes

**Features:**
- Colab file upload support
- Auto text extraction from multiple file formats
- Similarity calculation and ranking
- Summary statistics (mean, median, min, max)
- CSV export and download

**Best for**: Testing the system with your own resumes and job descriptions

---

### Notebook 4: `evaluation_and_visualization.ipynb`
**Purpose**: Evaluate and visualize model performance

**Includes:**
- Step-by-step preprocessing demonstration
- Top TF-IDF terms visualization
- Self-similarity validation (resume vs itself ~100%)
- Bar chart of top matches

**Best for**: Understanding how the model works and validating accuracy

---

## 🔧 How It Works

### 1. Text Preprocessing Pipeline
```
Raw Text
   ↓
Lowercase conversion
   ↓
Remove URLs, emails, HTML tags
   ↓
Remove punctuation and numbers
   ↓
Tokenization
   ↓
Remove stopwords (the, a, is, etc.)
   ↓
Lemmatization (running → run)
   ↓
Clean Text
```

### 2. TF-IDF Vectorization
- **TF (Term Frequency)**: How often a term appears in a document
- **IDF (Inverse Document Frequency)**: How rare/important a term is across all documents
- **Result**: Numerical vectors representing text importance

**Model Parameters:**
- `max_features=5000` - Top 5000 most important terms
- `ngram_range=(1,2)` - Single words + two-word phrases
- `min_df=2` - Term must appear in at least 2 documents
- `max_df=0.8` - Ignore terms appearing in >80% of documents

### 3. Cosine Similarity
Measures the angle between two vectors (0 = completely different, 1 = identical)

```
Similarity = (Job Vector · Resume Vector) / (||Job|| × ||Resume||)
```

**Interpretation:**
- 90-100%: Excellent match
- 70-89%: Good match
- 50-69%: Moderate match
- <50%: Poor match

---

## 🎨 Streamlit App Features

### Main Interface
- **Two-column layout**: Job description on left, resumes on right
- **Flexible input**: Upload files or paste text
- **Real-time processing**: Instant results after upload

### Results Display
1. **Summary Metrics**: Total resumes, best match, average, median
2. **Top 3 Cards**: Medal-styled cards for top matches
3. **Complete Leaderboard**: Sortable table with all results
4. **Bar Chart Visualization**: Visual comparison of match scores
5. **CSV Download**: Export results for further analysis

### Sidebar
- Instructions
- Model information
- Algorithm details

---

## 📊 Example Usage

### Command Line Quick Test
```python
from resume_utils import calculate_similarity, rank_candidates

job = "Python developer with machine learning experience"
resumes = [
    "5 years Python ML engineer with TensorFlow",
    "Marketing manager with content creation skills",
    "Data scientist proficient in Python and sklearn"
]

scores = calculate_similarity(job, resumes)
leaderboard = rank_candidates(scores, names=['Alice', 'Bob', 'Charlie'])
print(leaderboard)
```

**Output:**
```
   Rank Resume Name  Similarity (%)  Similarity Score
0     1       Alice           87.34              0.87
1     2     Charlie           72.15              0.72
2     3         Bob           15.43              0.15
```

---

## 🧪 Model Validation

The model is validated using:

1. **Self-similarity test**: Resume matched against itself should score ~100%
2. **Different domain test**: Completely different resumes should score <30%
3. **Preprocessing verification**: Visual inspection of cleaned text
4. **Top terms analysis**: Reviewing most important TF-IDF features

Run `evaluation_and_visualization.ipynb` to see full validation results.

---

## ⚙️ Customization

### Adjust TF-IDF Parameters

Edit in `train_tfidf_model.ipynb`:

```python
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,    # Change to 3000 or 10000
    ngram_range=(1, 2),   # Try (1,3) for trigrams
    min_df=2,             # Increase to filter rare terms
    max_df=0.8            # Decrease to filter common terms
)
```

### Modify Preprocessing

Edit `preprocess_text()` in `resume_utils.py`:
- Add domain-specific stopwords
- Keep numbers if important
- Adjust lemmatization settings

### Change Similarity Threshold

In `app.py`, add filtering:
```python
leaderboard = leaderboard[leaderboard['Similarity (%)'] > 50]
```

---

## 🐛 Troubleshooting

### Issue: Model file not found
**Solution**: Run `train_tfidf_model.ipynb` first to generate `models/tfidf_vectorizer.pkl`

### Issue: PDF extraction fails
**Solution**: Install additional library
```bash
pip install pdfplumber
```

### Issue: NLTK data not found
**Solution**: Download manually
```python
import nltk
nltk.download('all')
```

### Issue: Streamlit app won't start
**Solution**: Check port availability
```bash
streamlit run app.py --server.port 8502
```

### Issue: Low similarity scores for good matches
**Solutions**:
- Retrain model with larger dataset
- Increase `max_features` to 10000
- Check preprocessing (may be removing important terms)

---

## 📈 Performance Tips

1. **Large datasets**: Use batch processing in training notebook
2. **Faster extraction**: PDF extraction is slow; prefer DOCX or TXT when possible
3. **Better matches**: Include more diverse resumes in training dataset
4. **Memory optimization**: Reduce `max_features` if running out of memory

---

## 🔮 Future Enhancements

Possible improvements:
- [ ] Add transformer-based embeddings (BERT, sentence-transformers)
- [ ] Include skill extraction and keyword highlighting
- [ ] Add support for bulk job description processing
- [ ] Implement resume parsing (extract name, email, skills)
- [ ] Add database storage for results
- [ ] Create REST API for integration
- [ ] Add authentication and user management

---

## 📝 Requirements

- Python 3.8+
- 4GB RAM minimum
- 500MB disk space for dependencies
- Internet connection for NLTK downloads

---

## 💡 Tips for Best Results

1. **Quality dataset**: Train on diverse, well-written resumes
2. **Clean formatting**: Remove headers/footers from PDFs before upload
3. **Consistent language**: Use English for both JD and resumes
4. **Specific JDs**: More detailed job descriptions yield better matches
5. **Update model**: Retrain periodically with new resumes

---

## 🆘 Support

For issues or questions:
1. Check the **QUICK_START.md** for fast setup
2. Review **COMMANDS.md** for command reference
3. Check troubleshooting section above
4. Review notebook comments and docstrings

---

## ⭐ Acknowledgments

Built with:
- **scikit-learn**: TF-IDF implementation
- **NLTK**: Text preprocessing
- **Streamlit**: Web interface
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Visualizations

---

**Happy Matching! 🎉**
