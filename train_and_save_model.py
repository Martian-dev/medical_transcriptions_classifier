import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet, stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from scipy.sparse import hstack
import joblib
import os

print("Initialising final model training...")

# Download NLTK data if missing
for pkg in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'wordnet', 'stopwords']:
    try:
        nltk.data.find(f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

# 1. Load Data
df = pd.read_csv('dataset/mtsamples.csv')
df = df.rename(columns={'medical_specialty': 'specialty'})
df = df.dropna(subset=['transcription', 'specialty'])
df['specialty'] = df['specialty'].str.strip()
df['description'] = df['description'].fillna('')

TARGET_CLASSES = [
    'Cardiovascular / Pulmonary',
    'Orthopedic',
    'Obstetrics / Gynecology',
    'Gastroenterology',
    'Neurology',
]
df = df[df['specialty'].isin(TARGET_CLASSES)].reset_index(drop=True)

# 2. NLP Preprocessing functions
MEDICAL_ABBREVIATIONS = {
    r'\bHTN\b': 'hypertension', r'\bDM\b': 'diabetes mellitus',
    r'\bCAD\b': 'coronary artery disease', r'\bCHF\b': 'congestive heart failure',
    r'\bCOPD\b': 'chronic obstructive pulmonary disease',
    r'\bGERD\b': 'gastroesophageal reflux disease',
    r'\bAFib\b': 'atrial fibrillation', r'\bMI\b': 'myocardial infarction',
    r'\bCVA\b': 'cerebrovascular accident', r'\bDVT\b': 'deep vein thrombosis',
    r'\bPE\b': 'pulmonary embolism', r'\bUTI\b': 'urinary tract infection',
    r'\bSOB\b': 'shortness of breath',
    r'\bEKG\b': 'electrocardiogram', r'\bECG\b': 'electrocardiogram',
    r'\bCXR\b': 'chest xray', r'\bMRI\b': 'magnetic resonance imaging',
    r'\bCT\b': 'computed tomography',
}
STANDARD_STOPWORDS = set(stopwords.words('english'))
MEDICAL_STOPWORDS = {
    'patient', 'history', 'noted', 'reported', 'denies', 'year', 'old',
    'male', 'female', 'follow', 'return', 'also', 'well', 'would', 'one',
    'two', 'three', 'given', 'shows', 'number', 'day', 'week', 'month',
    'time', 'placed', 'using', 'used', 'performed', 'obtained',
}
ALL_STOPWORDS = STANDARD_STOPWORDS | MEDICAL_STOPWORDS
lemmatizer = WordNetLemmatizer()

def treebank_to_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    elif tag.startswith('V'): return wordnet.VERB
    elif tag.startswith('R'): return wordnet.ADV
    else: return wordnet.NOUN

HEADING_PATTERN = re.compile(r'(?:\.?\s*,\s*)?([A-Z][A-Z0-9\s/\-,]+)\s*:\s*[,\s]*', re.MULTILINE)

def extract_headings(text):
    if not isinstance(text, str): return ''
    headings = HEADING_PATTERN.findall(text)
    return ' '.join([h.strip().lower() for h in headings if len(h.strip()) > 1])

def preprocess_text(text):
    if not isinstance(text, str) or not text.strip(): return ""
    for pattern, expansion in MEDICAL_ABBREVIATIONS.items():
        text = re.sub(pattern, expansion, text)
    text = text.lower()
    text = re.sub(r'\b\d+\.?\d*\s*(?:mmhg|mg|meq|g|u|mcg|ml|l|kg|lbs?|cm|mm|%|bpm)\b', ' ', text)
    text = re.sub(r'\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\b', ' ', text)
    text = re.sub(r'[^a-z\s\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag([t for t in tokens if len(t) > 2])
    lemmatized = [lemmatizer.lemmatize(word, pos=treebank_to_wordnet_pos(tag)) 
                  for word, tag in tagged if tag.startswith(('N', 'V', 'J', 'R'))]
    filtered = [t for t in lemmatized if t not in ALL_STOPWORDS and len(t) > 2]
    return ' '.join(filtered)

print("Preprocessing full dataset...")
df['headings'] = df['transcription'].apply(extract_headings)
df['processed_transcription'] = df['transcription'].apply(preprocess_text)
df['processed_description'] = df['description'].apply(preprocess_text)

print("Extracting features...")
tfidf_trans = TfidfVectorizer(ngram_range=(1, 3), max_df=0.80, min_df=2, sublinear_tf=True, max_features=20000)
tfidf_desc = TfidfVectorizer(ngram_range=(1, 3), max_df=0.85, min_df=2, sublinear_tf=True, max_features=5000)
tfidf_head = TfidfVectorizer(ngram_range=(1, 2), max_df=0.90, min_df=2, sublinear_tf=True, max_features=3000)

X_all_trans = tfidf_trans.fit_transform(df['processed_transcription'])
X_all_desc = tfidf_desc.fit_transform(df['processed_description'])
X_all_head = tfidf_head.fit_transform(df['headings'])

X_all_combined = hstack([X_all_trans, X_all_desc, X_all_head])
y_all = df['specialty']

print("Training high-accuracy classifier on full dataset...")
lr_model = LogisticRegression(
    C=0.5, solver='lbfgs', max_iter=2000,
    class_weight='balanced', multi_class='multinomial', random_state=42
)
lr_model.fit(X_all_combined, y_all)

# Save the Pipeline
model_pipeline = {
    'tfidf_trans': tfidf_trans,
    'tfidf_desc': tfidf_desc,
    'tfidf_head': tfidf_head,
    'classifier': lr_model,
    'target_classes': TARGET_CLASSES
}

save_path = 'medical_specialty_pipeline.joblib'
joblib.dump(model_pipeline, save_path)

print(f"\nTraining score accuracy: {accuracy_score(y_all, lr_model.predict(X_all_combined)):.4f}")
print(f"Successfully saved final model pipeline mapping {len(TARGET_CLASSES)} classes to: {os.path.abspath(save_path)}")
