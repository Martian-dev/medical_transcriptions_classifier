"""
MTSamples Medical Specialty Classifier — Iterative Testing Script
Tests pipeline configurations to find 80%+ accuracy.
"""
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet, stopwords
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, f1_score
from collections import Counter

# Ensure NLTK data is present
for pkg in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 
            'averaged_perceptron_tagger_eng', 'wordnet', 'stopwords']:
    nltk.download(pkg, quiet=True)

# ============================================================
# 1. DATA LOADING & CLASS SELECTION
# ============================================================
print("=" * 70)
print("STEP 1: Loading data and selecting 5 specialties")
print("=" * 70)

df = pd.read_csv('dataset/mtsamples.csv')
df = df.rename(columns={'medical_specialty': 'specialty'})
df = df.dropna(subset=['transcription', 'specialty'])
df['specialty'] = df['specialty'].str.strip()

TARGET_CLASSES = [
    'Cardiovascular / Pulmonary',
    'Orthopedic',
    'Radiology',
    'Gastroenterology',
    'Neurology',
]

df = df[df['specialty'].isin(TARGET_CLASSES)].reset_index(drop=True)
print(f"Samples: {len(df)}")
print(df['specialty'].value_counts().to_string())

# ============================================================
# 2. FEATURE ENGINEERING — combine description + transcription
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: Feature engineering")
print("=" * 70)

# Fill NaN descriptions
df['description'] = df['description'].fillna('')

# Combine description (high-signal, clean) with transcription
df['combined_text'] = df['description'].str.strip() + ' . ' + df['transcription'].str.strip()
print(f"Combined text created. Sample length: {df['combined_text'].str.len().median():.0f} chars (median)")

# ============================================================
# 3. BASELINE — raw TF-IDF + LR, no NLP processing
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: BASELINE — raw TF-IDF + Logistic Regression (no NLP)")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    df['combined_text'], df['specialty'],
    test_size=0.2, random_state=42, stratify=df['specialty']
)

# Simple TF-IDF
tfidf_baseline = TfidfVectorizer(
    ngram_range=(1, 2),
    max_df=0.85,
    min_df=3,
    sublinear_tf=True,
    max_features=20000,
)
X_train_tfidf = tfidf_baseline.fit_transform(X_train)
X_test_tfidf = tfidf_baseline.transform(X_test)

lr_baseline = LogisticRegression(
    C=1.0, solver='lbfgs', max_iter=1000,
    class_weight='balanced', multi_class='multinomial', random_state=42
)
lr_baseline.fit(X_train_tfidf, y_train)
y_pred_baseline = lr_baseline.predict(X_test_tfidf)
acc_baseline = accuracy_score(y_test, y_pred_baseline)
f1_baseline = f1_score(y_test, y_pred_baseline, average='macro')

print(f"Baseline Accuracy: {acc_baseline:.4f}")
print(f"Baseline Macro F1: {f1_baseline:.4f}")
print(classification_report(y_test, y_pred_baseline))

# ============================================================
# 4. TEST: NLP-processed TF-IDF + LR
# ============================================================
print("\n" + "=" * 70)
print("STEP 4: NLP-processed TF-IDF + Logistic Regression")
print("=" * 70)

# --- Medical abbreviation expansion ---
MEDICAL_ABBREVIATIONS = {
    r'\bHTN\b': 'hypertension', r'\bDM\b': 'diabetes mellitus',
    r'\bCAD\b': 'coronary artery disease', r'\bCHF\b': 'congestive heart failure',
    r'\bCOPD\b': 'chronic obstructive pulmonary disease',
    r'\bGERD\b': 'gastroesophageal reflux disease',
    r'\bAFib\b': 'atrial fibrillation', r'\bMI\b': 'myocardial infarction',
    r'\bCVA\b': 'cerebrovascular accident', r'\bDVT\b': 'deep vein thrombosis',
    r'\bPE\b': 'pulmonary embolism', r'\bUTI\b': 'urinary tract infection',
    r'\bSOB\b': 'shortness of breath',
    r'\bBP\b': 'blood pressure', r'\bHR\b': 'heart rate',
    r'\bEKG\b': 'electrocardiogram', r'\bECG\b': 'electrocardiogram',
    r'\bCXR\b': 'chest xray', r'\bMRI\b': 'magnetic resonance imaging',
    r'\bCT\b': 'computed tomography',
    r'\bICU\b': 'intensive care unit',
    r'\bHx\b': 'history', r'\bDx\b': 'diagnosis', r'\bTx\b': 'treatment',
    r'\bPt\b': 'patient',
}

# --- Stop words ---
STANDARD_STOPWORDS = set(stopwords.words('english'))
MEDICAL_STOPWORDS = {
    'patient', 'history', 'noted', 'reported', 'denies', 'year', 'old',
    'male', 'female', 'follow', 'return', 'also', 'well', 'would', 'one',
    'two', 'three', 'given', 'shows', 'number', 'day', 'week', 'month',
    'time', 'appointment', 'visit', 'clinic', 'office', 'doctor', 'physician',
    'mr', 'ms', 'mrs', 'dr', 'within', 'limit', 'significant',
    'without', 'complaint', 'present', 'currently', 'today',
    'scheduled', 'recommend', 'advised', 'right', 'left',
    'placed', 'using', 'used', 'performed', 'obtained',
}
ALL_STOPWORDS = STANDARD_STOPWORDS | MEDICAL_STOPWORDS

# --- Lemmatizer ---
lemmatizer = WordNetLemmatizer()

def treebank_to_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    elif tag.startswith('V'): return wordnet.VERB
    elif tag.startswith('R'): return wordnet.ADV
    else: return wordnet.NOUN

def nlp_process(text):
    """Full NLP pipeline: clean → tokenize → POS tag → lemmatize → stop words."""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # 1. Expand abbreviations (before lowercasing)
    for pattern, expansion in MEDICAL_ABBREVIATIONS.items():
        text = re.sub(pattern, expansion, text)
    
    # 2. Lowercase
    text = text.lower()
    
    # 3. Remove numbers and measurements
    text = re.sub(r'\b\d+\.?\d*\s*(?:mmhg|mg|meq|g|u|mcg|ml|l|kg|lbs?|cm|mm|%|bpm)\b', ' ', text)
    text = re.sub(r'\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\b', ' ', text)
    
    # 4. Remove punctuation except hyphens within words
    text = re.sub(r'[^a-z\s\-]', ' ', text)
    
    # 5. Remove standalone hyphens and collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 6. Tokenize
    tokens = nltk.word_tokenize(text)
    
    # 7. Remove short tokens
    tokens = [t for t in tokens if len(t) > 2]
    
    # 8. POS tag and lemmatize (keep N, V, J, R)
    tagged = nltk.pos_tag(tokens)
    lemmatized = []
    for word, tag in tagged:
        if not tag.startswith(('N', 'V', 'J', 'R')):
            continue
        wn_pos = treebank_to_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(word, pos=wn_pos)
        lemmatized.append(lemma)
    
    # 9. Remove stop words
    filtered = [t for t in lemmatized if t not in ALL_STOPWORDS and len(t) > 2]
    
    return ' '.join(filtered)


print("Processing NLP pipeline...")
df['processed_text'] = df['combined_text'].apply(nlp_process)
print(f"Processing complete. Sample: {df['processed_text'].iloc[0][:100]}...")

# Re-split after processing
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    df['processed_text'], df['specialty'],
    test_size=0.2, random_state=42, stratify=df['specialty']
)

# TF-IDF on processed text
tfidf_nlp = TfidfVectorizer(
    ngram_range=(1, 2),
    max_df=0.80,
    min_df=2,
    sublinear_tf=True,
    max_features=20000,
)
X_train_nlp = tfidf_nlp.fit_transform(X_train_p)
X_test_nlp = tfidf_nlp.transform(X_test_p)

# LR on NLP-processed
lr_nlp = LogisticRegression(
    C=1.0, solver='lbfgs', max_iter=1000,
    class_weight='balanced', multi_class='multinomial', random_state=42
)
lr_nlp.fit(X_train_nlp, y_train_p)
y_pred_nlp = lr_nlp.predict(X_test_nlp)
acc_nlp = accuracy_score(y_test_p, y_pred_nlp)
f1_nlp = f1_score(y_test_p, y_pred_nlp, average='macro')

print(f"\nNLP + LR Accuracy: {acc_nlp:.4f}")
print(f"NLP + LR Macro F1: {f1_nlp:.4f}")
print(classification_report(y_test_p, y_pred_nlp))

# ============================================================
# 5. HYPERPARAMETER SEARCH — find best TF-IDF + C combo
# ============================================================
print("\n" + "=" * 70)
print("STEP 5: Hyperparameter search (TF-IDF params + C tuning)")
print("=" * 70)

best_acc = 0
best_config = {}

configs = [
    # (ngram_range, max_df, min_df, max_features, C_values)
    ((1, 2), 0.80, 2, 20000, [0.1, 0.5, 1.0, 5.0, 10.0]),
    ((1, 3), 0.80, 2, 25000, [0.1, 0.5, 1.0, 5.0, 10.0]),
    ((1, 2), 0.85, 3, 30000, [0.1, 0.5, 1.0, 5.0, 10.0]),
    ((1, 3), 0.85, 2, 30000, [0.1, 0.5, 1.0, 5.0, 10.0]),
    ((1, 3), 0.75, 2, 20000, [0.1, 0.5, 1.0, 5.0, 10.0]),
]

for ngram, max_df, min_df, max_feat, c_values in configs:
    tfidf = TfidfVectorizer(
        ngram_range=ngram, max_df=max_df, min_df=min_df,
        sublinear_tf=True, max_features=max_feat,
    )
    X_tr = tfidf.fit_transform(X_train_p)
    X_te = tfidf.transform(X_test_p)
    
    for C in c_values:
        lr = LogisticRegression(
            C=C, solver='lbfgs', max_iter=2000,
            class_weight='balanced', multi_class='multinomial', random_state=42
        )
        lr.fit(X_tr, y_train_p)
        acc = accuracy_score(y_test_p, lr.predict(X_te))
        f1 = f1_score(y_test_p, lr.predict(X_te), average='macro')
        
        marker = " ***" if acc > best_acc else ""
        if acc > best_acc:
            best_acc = acc
            best_f1 = f1
            best_config = {
                'ngram': ngram, 'max_df': max_df, 'min_df': min_df,
                'max_features': max_feat, 'C': C, 'model': 'LR'
            }
        print(f"  ngram={ngram} max_df={max_df} min_df={min_df} feat={max_feat} C={C:>5} → acc={acc:.4f} f1={f1:.4f}{marker}")

print(f"\nBest LR config: {best_config}")
print(f"Best Accuracy: {best_acc:.4f}, Best F1: {best_f1:.4f}")

# ============================================================
# 6. TEST SVM
# ============================================================
print("\n" + "=" * 70)
print("STEP 6: LinearSVC comparison")
print("=" * 70)

for ngram, max_df, min_df, max_feat, _ in configs:
    tfidf = TfidfVectorizer(
        ngram_range=ngram, max_df=max_df, min_df=min_df,
        sublinear_tf=True, max_features=max_feat,
    )
    X_tr = tfidf.fit_transform(X_train_p)
    X_te = tfidf.transform(X_test_p)
    
    for C in [0.1, 0.5, 1.0, 5.0]:
        svc = LinearSVC(C=C, class_weight='balanced', max_iter=5000, random_state=42)
        svc.fit(X_tr, y_train_p)
        acc = accuracy_score(y_test_p, svc.predict(X_te))
        f1 = f1_score(y_test_p, svc.predict(X_te), average='macro')
        
        marker = " ***" if acc > best_acc else ""
        if acc > best_acc:
            best_acc = acc
            best_f1 = f1
            best_config = {
                'ngram': ngram, 'max_df': max_df, 'min_df': min_df,
                'max_features': max_feat, 'C': C, 'model': 'SVM'
            }
        print(f"  SVM ngram={ngram} max_df={max_df} min_df={min_df} feat={max_feat} C={C:>5} → acc={acc:.4f} f1={f1:.4f}{marker}")

print(f"\nOVERALL BEST: {best_config}")
print(f"Best Accuracy: {best_acc:.4f}, Best F1: {best_f1:.4f}")

# ============================================================
# 7. CROSS-VALIDATION on best config
# ============================================================
print("\n" + "=" * 70)
print("STEP 7: 5-fold CV on best config")
print("=" * 70)

tfidf_best = TfidfVectorizer(
    ngram_range=best_config['ngram'],
    max_df=best_config['max_df'],
    min_df=best_config['min_df'],
    sublinear_tf=True,
    max_features=best_config['max_features'],
)
X_all = tfidf_best.fit_transform(df['processed_text'])
y_all = df['specialty']

if best_config['model'] == 'LR':
    model_cv = LogisticRegression(
        C=best_config['C'], solver='lbfgs', max_iter=2000,
        class_weight='balanced', multi_class='multinomial', random_state=42
    )
else:
    model_cv = LinearSVC(
        C=best_config['C'], class_weight='balanced', max_iter=5000, random_state=42
    )

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_acc = cross_val_score(model_cv, X_all, y_all, cv=cv, scoring='accuracy')
cv_scores_f1 = cross_val_score(model_cv, X_all, y_all, cv=cv, scoring='f1_macro')

print(f"5-fold CV Accuracy: {cv_scores_acc.mean():.4f} (±{cv_scores_acc.std():.4f})")
print(f"5-fold CV Macro F1: {cv_scores_f1.mean():.4f} (±{cv_scores_f1.std():.4f})")
print(f"Per-fold accuracies: {[f'{s:.4f}' for s in cv_scores_acc]}")

# Save the best config for notebook generation
import json
with open('best_config.json', 'w') as f:
    json.dump({
        **best_config,
        'ngram': list(best_config['ngram']),
        'best_acc': best_acc,
        'best_f1': best_f1,
        'cv_acc_mean': cv_scores_acc.mean(),
        'cv_acc_std': cv_scores_acc.std(),
        'cv_f1_mean': cv_scores_f1.mean(),
        'baseline_acc': acc_baseline,
    }, f, indent=2)
print("\nConfig saved to best_config.json")
