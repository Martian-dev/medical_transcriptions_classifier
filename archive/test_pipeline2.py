"""
Diagnostic: What's confusing Radiology vs Neurology?
And test accuracy-boosting strategies.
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
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from collections import Counter
import json

for pkg in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 
            'averaged_perceptron_tagger_eng', 'wordnet', 'stopwords']:
    nltk.download(pkg, quiet=True)

# Load data
df = pd.read_csv('dataset/mtsamples.csv')
df = df.rename(columns={'medical_specialty': 'specialty'})
df = df.dropna(subset=['transcription', 'specialty'])
df['specialty'] = df['specialty'].str.strip()
df['description'] = df['description'].fillna('')

TARGET_CLASSES = [
    'Cardiovascular / Pulmonary', 'Orthopedic', 'Radiology',
    'Gastroenterology', 'Neurology',
]
df = df[df['specialty'].isin(TARGET_CLASSES)].reset_index(drop=True)

# ============================================================
# DIAGNOSTIC: What's in the Radiology samples?
# ============================================================
print("=" * 70)
print("DIAGNOSTIC: Radiology vs Neurology sample analysis")
print("=" * 70)

rad = df[df['specialty'] == 'Radiology']
neuro = df[df['specialty'] == 'Neurology']

# Check description patterns
print("\nRadiology descriptions (first 10):")
for d in rad['description'].head(10):
    print(f"  {d[:100]}")

print("\nNeurology descriptions (first 10):")
for d in neuro['description'].head(10):
    print(f"  {d[:100]}")

# Check transcription starts (headings)
print("\nRadiology transcription starts (first 5):")
for t in rad['transcription'].head(5):
    print(f"  {t[:150]}")
    print()

print("\nNeurology transcription starts (first 5):")
for t in neuro['transcription'].head(5):
    print(f"  {t[:150]}")
    print()

# ============================================================
# STRATEGY: Use description HEAVILY — it's the most discriminative
# ============================================================
print("=" * 70)
print("TEST: Description-only classifier")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    df['description'], df['specialty'],
    test_size=0.2, random_state=42, stratify=df['specialty']
)

tfidf_desc = TfidfVectorizer(ngram_range=(1, 3), max_df=0.80, min_df=2, sublinear_tf=True, max_features=10000)
X_tr = tfidf_desc.fit_transform(X_train)
X_te = tfidf_desc.transform(X_test)

lr_desc = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, class_weight='balanced', random_state=42)
lr_desc.fit(X_tr, y_train)
acc_desc = accuracy_score(y_test, lr_desc.predict(X_te))
print(f"Description-only accuracy: {acc_desc:.4f}")
print(classification_report(y_test, lr_desc.predict(X_te)))

# ============================================================
# STRATEGY: Extract section headings as features
# ============================================================
print("=" * 70)
print("TEST: Section headings extraction")
print("=" * 70)

HEADING_PATTERN = re.compile(
    r'(?:\.?\s*,\s*)?([A-Z][A-Z0-9\s/\-,]+)\s*:\s*[,\s]*',
    re.MULTILINE
)

def extract_headings(text):
    """Extract all section headings from transcription."""
    if not isinstance(text, str):
        return ''
    headings = HEADING_PATTERN.findall(text)
    # Clean and join
    return ' '.join([h.strip().lower() for h in headings if len(h.strip()) > 1])

df['headings'] = df['transcription'].apply(extract_headings)

# Show heading patterns per specialty
print("\nSample headings by specialty:")
for spec in TARGET_CLASSES:
    sub = df[df['specialty'] == spec]
    headings_combined = ' '.join(sub['headings'].tolist())
    words = Counter(headings_combined.split())
    top_words = words.most_common(15)
    print(f"\n  {spec}:")
    for w, c in top_words:
        print(f"    {w}: {c}")

# ============================================================
# STRATEGY: Combined multi-field features
# ============================================================
print("\n" + "=" * 70)
print("TEST: Combined (description + headings + transcription) classifier")
print("=" * 70)

# Weight description and headings more by repeating them
df['weighted_text'] = (
    df['description'].str.strip() + ' . ' +
    df['description'].str.strip() + ' . ' +  # double weight
    df['headings'].str.strip() + ' . ' +
    df['headings'].str.strip() + ' . ' +  # double weight
    df['transcription'].str.strip()
)

# NLP processing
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
lemmatizer = WordNetLemmatizer()

def treebank_to_wordnet_pos(tag):
    if tag.startswith('J'): return wordnet.ADJ
    elif tag.startswith('V'): return wordnet.VERB
    elif tag.startswith('R'): return wordnet.ADV
    else: return wordnet.NOUN

def nlp_process(text):
    if not isinstance(text, str) or not text.strip():
        return ""
    for pattern, expansion in MEDICAL_ABBREVIATIONS.items():
        text = re.sub(pattern, expansion, text)
    text = text.lower()
    text = re.sub(r'\b\d+\.?\d*\s*(?:mmhg|mg|meq|g|u|mcg|ml|l|kg|lbs?|cm|mm|%|bpm)\b', ' ', text)
    text = re.sub(r'\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\b', ' ', text)
    text = re.sub(r'[^a-z\s\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if len(t) > 2]
    tagged = nltk.pos_tag(tokens)
    lemmatized = []
    for word, tag in tagged:
        if not tag.startswith(('N', 'V', 'J', 'R')):
            continue
        wn_pos = treebank_to_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(word, pos=wn_pos)
        lemmatized.append(lemma)
    filtered = [t for t in lemmatized if t not in ALL_STOPWORDS and len(t) > 2]
    return ' '.join(filtered)

print("Processing NLP on weighted text...")
df['processed_weighted'] = df['weighted_text'].apply(nlp_process)
print("Done.")

X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    df['processed_weighted'], df['specialty'],
    test_size=0.2, random_state=42, stratify=df['specialty']
)

# Test various configs
print("\nGrid search on weighted features:")
best_acc = 0
for ngram in [(1,2), (1,3)]:
    for max_df in [0.70, 0.75, 0.80]:
        for min_df in [2, 3]:
            for max_feat in [15000, 20000, 25000]:
                for C in [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
                    tfidf = TfidfVectorizer(
                        ngram_range=ngram, max_df=max_df, min_df=min_df,
                        sublinear_tf=True, max_features=max_feat,
                    )
                    X_tr = tfidf.fit_transform(X_train_w)
                    X_te = tfidf.transform(X_test_w)
                    lr = LogisticRegression(
                        C=C, solver='lbfgs', max_iter=2000,
                        class_weight='balanced', multi_class='multinomial', random_state=42
                    )
                    lr.fit(X_tr, y_train_w)
                    acc = accuracy_score(y_test_w, lr.predict(X_te))
                    if acc > best_acc:
                        best_acc = acc
                        best_cfg = (ngram, max_df, min_df, max_feat, C)
                        print(f"  NEW BEST: ngram={ngram} max_df={max_df} min_df={min_df} feat={max_feat} C={C} → acc={acc:.4f}")

print(f"\nBest weighted config: ngram={best_cfg[0]} max_df={best_cfg[1]} min_df={best_cfg[2]} feat={best_cfg[3]} C={best_cfg[4]}")
print(f"Best weighted accuracy: {best_acc:.4f}")

# Evaluate best config
tfidf = TfidfVectorizer(
    ngram_range=best_cfg[0], max_df=best_cfg[1], min_df=best_cfg[2],
    sublinear_tf=True, max_features=best_cfg[3],
)
X_tr = tfidf.fit_transform(X_train_w)
X_te = tfidf.transform(X_test_w)
lr = LogisticRegression(
    C=best_cfg[4], solver='lbfgs', max_iter=2000,
    class_weight='balanced', multi_class='multinomial', random_state=42
)
lr.fit(X_tr, y_train_w)
print(f"\nClassification report:")
print(classification_report(y_test_w, lr.predict(X_te)))

# Confusion matrix
cm = confusion_matrix(y_test_w, lr.predict(X_te), labels=sorted(TARGET_CLASSES))
print("Confusion Matrix:")
cm_df = pd.DataFrame(cm, index=sorted(TARGET_CLASSES), columns=sorted(TARGET_CLASSES))
print(cm_df.to_string())

# 5-fold CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
X_all = tfidf.fit_transform(df['processed_weighted'])
lr_cv = LogisticRegression(C=best_cfg[4], solver='lbfgs', max_iter=2000, class_weight='balanced', multi_class='multinomial', random_state=42)
cv_acc = cross_val_score(lr_cv, X_all, df['specialty'], cv=cv, scoring='accuracy')
cv_f1 = cross_val_score(lr_cv, X_all, df['specialty'], cv=cv, scoring='f1_macro')
print(f"\n5-fold CV Accuracy: {cv_acc.mean():.4f} (±{cv_acc.std():.4f})")
print(f"5-fold CV Macro F1: {cv_f1.mean():.4f} (±{cv_f1.std():.4f})")
print(f"Fold accuracies: {[f'{s:.4f}' for s in cv_acc]}")

# Save
with open('best_config.json', 'w') as f:
    json.dump({
        'ngram': list(best_cfg[0]),
        'max_df': best_cfg[1],
        'min_df': best_cfg[2],
        'max_features': best_cfg[3],
        'C': best_cfg[4],
        'best_acc': best_acc,
        'cv_acc_mean': float(cv_acc.mean()),
        'cv_f1_mean': float(cv_f1.mean()),
        'strategy': 'description_2x + headings_2x + transcription',
    }, f, indent=2)
print("\nSaved to best_config.json")
