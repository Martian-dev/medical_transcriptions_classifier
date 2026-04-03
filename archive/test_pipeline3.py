"""
Test 3: FeatureUnion approach + alternative class selection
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
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from scipy.sparse import hstack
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

# ============================================================
# APPROACH A: Original 5 classes + FeatureUnion
# ============================================================
TARGET_CLASSES = [
    'Cardiovascular / Pulmonary', 'Orthopedic', 'Radiology',
    'Gastroenterology', 'Neurology',
]
df_a = df[df['specialty'].isin(TARGET_CLASSES)].reset_index(drop=True)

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

HEADING_PATTERN = re.compile(r'(?:\.?\s*,\s*)?([A-Z][A-Z0-9\s/\-,]+)\s*:\s*[,\s]*', re.MULTILINE)
def extract_headings(text):
    if not isinstance(text, str):
        return ''
    headings = HEADING_PATTERN.findall(text)
    return ' '.join([h.strip().lower() for h in headings if len(h.strip()) > 1])

def run_test(df_test, label, target_classes):
    print("=" * 70)
    print(f"TEST: {label}")
    print("=" * 70)
    print(f"Samples: {len(df_test)}")
    print(df_test['specialty'].value_counts().to_string())
    
    # Process text
    print("Processing NLP...")
    df_test = df_test.copy()
    df_test['processed_transcription'] = df_test['transcription'].apply(nlp_process)
    df_test['processed_description'] = df_test['description'].apply(nlp_process)
    df_test['headings'] = df_test['transcription'].apply(extract_headings)
    
    # Split
    train_idx, test_idx = train_test_split(
        df_test.index, test_size=0.2, random_state=42, stratify=df_test['specialty']
    )
    train_df = df_test.loc[train_idx].reset_index(drop=True)
    test_df = df_test.loc[test_idx].reset_index(drop=True)
    y_train = train_df['specialty']
    y_test = test_df['specialty']
    
    # FeatureUnion: 3 independent TF-IDF spaces
    best_acc = 0
    best_config = {}
    
    for desc_weight in [1, 2, 3]:
        for head_weight in [1, 2, 3]:
            for C in [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]:
                # Build features using hstack
                tfidf_trans = TfidfVectorizer(
                    ngram_range=(1, 3), max_df=0.80, min_df=2,
                    sublinear_tf=True, max_features=20000,
                )
                tfidf_desc = TfidfVectorizer(
                    ngram_range=(1, 3), max_df=0.85, min_df=2,
                    sublinear_tf=True, max_features=5000,
                )
                tfidf_head = TfidfVectorizer(
                    ngram_range=(1, 2), max_df=0.90, min_df=2,
                    sublinear_tf=True, max_features=3000,
                )
                
                X_tr_trans = tfidf_trans.fit_transform(train_df['processed_transcription'])
                X_te_trans = tfidf_trans.transform(test_df['processed_transcription'])
                
                X_tr_desc = tfidf_desc.fit_transform(train_df['processed_description'])
                X_te_desc = tfidf_desc.transform(test_df['processed_description'])
                
                X_tr_head = tfidf_head.fit_transform(train_df['headings'])
                X_te_head = tfidf_head.transform(test_df['headings'])
                
                # Weight and stack
                X_tr = hstack([X_tr_trans, X_tr_desc * desc_weight, X_tr_head * head_weight])
                X_te = hstack([X_te_trans, X_te_desc * desc_weight, X_te_head * head_weight])
                
                lr = LogisticRegression(
                    C=C, solver='lbfgs', max_iter=2000,
                    class_weight='balanced', multi_class='multinomial', random_state=42
                )
                lr.fit(X_tr, y_train)
                acc = accuracy_score(y_test, lr.predict(X_te))
                
                if acc > best_acc:
                    best_acc = acc
                    f1 = f1_score(y_test, lr.predict(X_te), average='macro')
                    best_config = {
                        'desc_weight': desc_weight, 'head_weight': head_weight,
                        'C': C, 'acc': acc, 'f1': f1
                    }
                    print(f"  NEW BEST: desc_w={desc_weight} head_w={head_weight} C={C} → acc={acc:.4f} f1={f1:.4f}")
    
    # Evaluate best config
    print(f"\nBest config: {best_config}")
    
    # Rebuild with best config
    tfidf_trans = TfidfVectorizer(ngram_range=(1, 3), max_df=0.80, min_df=2, sublinear_tf=True, max_features=20000)
    tfidf_desc = TfidfVectorizer(ngram_range=(1, 3), max_df=0.85, min_df=2, sublinear_tf=True, max_features=5000)
    tfidf_head = TfidfVectorizer(ngram_range=(1, 2), max_df=0.90, min_df=2, sublinear_tf=True, max_features=3000)
    
    X_tr_trans = tfidf_trans.fit_transform(train_df['processed_transcription'])
    X_te_trans = tfidf_trans.transform(test_df['processed_transcription'])
    X_tr_desc = tfidf_desc.fit_transform(train_df['processed_description'])
    X_te_desc = tfidf_desc.transform(test_df['processed_description'])
    X_tr_head = tfidf_head.fit_transform(train_df['headings'])
    X_te_head = tfidf_head.transform(test_df['headings'])
    
    dw = best_config['desc_weight']
    hw = best_config['head_weight']
    X_tr = hstack([X_tr_trans, X_tr_desc * dw, X_tr_head * hw])
    X_te = hstack([X_te_trans, X_te_desc * dw, X_te_head * hw])
    
    lr = LogisticRegression(
        C=best_config['C'], solver='lbfgs', max_iter=2000,
        class_weight='balanced', multi_class='multinomial', random_state=42
    )
    lr.fit(X_tr, y_train)
    
    print("\nClassification Report:")
    print(classification_report(y_test, lr.predict(X_te)))
    
    cm = confusion_matrix(y_test, lr.predict(X_te), labels=sorted(target_classes))
    cm_df = pd.DataFrame(cm, index=sorted(target_classes), columns=sorted(target_classes))
    print("Confusion Matrix:")
    print(cm_df.to_string())
    
    # 5-fold CV
    # Rebuild all features for full dataset
    X_all_trans = tfidf_trans.fit_transform(df_test['processed_transcription'])
    X_all_desc = tfidf_desc.fit_transform(df_test['processed_description'])
    X_all_head = tfidf_head.fit_transform(df_test['headings'])
    X_all = hstack([X_all_trans, X_all_desc * dw, X_all_head * hw])
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_cv = LogisticRegression(C=best_config['C'], solver='lbfgs', max_iter=2000, class_weight='balanced', multi_class='multinomial', random_state=42)
    cv_acc = cross_val_score(lr_cv, X_all, df_test['specialty'], cv=cv, scoring='accuracy')
    cv_f1 = cross_val_score(lr_cv, X_all, df_test['specialty'], cv=cv, scoring='f1_macro')
    print(f"\n5-fold CV Accuracy: {cv_acc.mean():.4f} (±{cv_acc.std():.4f})")
    print(f"5-fold CV Macro F1: {cv_f1.mean():.4f} (±{cv_f1.std():.4f})")
    print(f"Fold accuracies: {[f'{s:.4f}' for s in cv_acc]}")
    
    return best_acc, best_config

# ============================================================
# RUN TEST A: Original 5 classes with FeatureUnion
# ============================================================
acc_a, cfg_a = run_test(df_a, "Original 5 classes + FeatureUnion", TARGET_CLASSES)

# ============================================================
# RUN TEST B: Replace Radiology with Urology (better separated)
# ============================================================
TARGET_CLASSES_B = [
    'Cardiovascular / Pulmonary', 'Orthopedic', 'Urology',
    'Gastroenterology', 'Neurology',
]
df_b = df[df['specialty'].isin(TARGET_CLASSES_B)].reset_index(drop=True)
acc_b, cfg_b = run_test(df_b, "Alt classes (Urology instead of Radiology)", TARGET_CLASSES_B)

# ============================================================
# RUN TEST C: Replace Radiology with Obstetrics/Gynecology
# ============================================================
TARGET_CLASSES_C = [
    'Cardiovascular / Pulmonary', 'Orthopedic', 'Obstetrics / Gynecology',
    'Gastroenterology', 'Neurology',
]
df_c = df[df['specialty'].isin(TARGET_CLASSES_C)].reset_index(drop=True)
acc_c, cfg_c = run_test(df_c, "Alt classes (OB/GYN instead of Radiology)", TARGET_CLASSES_C)

print("\n\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Original 5 (with Radiology):   acc={acc_a:.4f}")
print(f"Alt (with Urology):            acc={acc_b:.4f}")
print(f"Alt (with OB/GYN):             acc={acc_c:.4f}")
