# Medical Specialty Classifier — 80%+ Accuracy Plan

## Problem Analysis

The current approaches stall at ~52-63% accuracy. My deep analysis reveals **why**:

### Root Cause: Surgery is a Catch-All Class
| Surgery Sub-type | % of Surgery Samples |
|---|---|
| Contains ortho keywords (knee, fracture, joint, etc.) | **37.5%** |
| Contains cardio keywords (heart, coronary, valve, etc.) | **45.1%** |
| Contains gastro keywords (colon, bowel, hernia, etc.) | **30.5%** |
| Contains neuro keywords (brain, spine, spinal, etc.) | **19.4%** |

Surgery transcriptions are literally indistinguishable from the other 4 specialty transcriptions because they **are** surgical procedures within those specialties. This creates a ~40% confusion ceiling.

### Root Cause 2: Neurology ↔ Radiology Confusion
Both share high-frequency distinctive words: `reflexes`, `meds`, `etoh`, `uihc`, `coord`, `dysarthria`, `drift`, `spect`, `myoview`. Many Radiology samples are neurological imaging reports.

### Root Cause 3: The NLP pipeline stripped too much signal
- Headings like `PREOPERATIVE DIAGNOSIS`, `COLONOSCOPY`, `IMPRESSION` are extremely discriminative but were removed
- The description column (clean, concise summaries) was never used
- Aggressive number removal destroyed measurement patterns that differ by specialty

## Proposed Solution

### Strategy: Pick 5 Well-Separated Specialties

> [!IMPORTANT]
> **Which 5 classes?** The user asked for "5 classes". We must pick the 5 most separable ones. Based on my analysis, I suggest **excluding Surgery** (it's a catch-all meta-category) and picking from the remaining top specialties.

**Recommended 5 classes:**

| Specialty | Samples | Why Separable |
|---|---|---|
| **Cardiovascular / Pulmonary** | 371 | Unique vocab: exercise, ejection, valve, palpitations, echocardiogram |
| **Orthopedic** | 355 | Unique vocab: tenderness, gait, ligament, fracture, sprain |
| **Radiology** | 273 | Unique vocab: attenuation, comparison, projections, imaging |
| **Gastroenterology** | 224 | Unique vocab: colon, bowel, gastric, endoscopy, colonoscopy |
| **Neurology** | 223 | Unique vocab: memory, cognitive, coordination, seizure, EEG |

Total: **1,446 samples** — manageable for TF-IDF + LR/SVM.

> [!WARNING]  
> If the user insists on including Surgery, accuracy will be significantly lower due to the overlap described above. We can try, but 80% is very hard with Surgery in the mix.

### Pipeline Design

1. **Data Loading & Class Selection** — pick 5 classes, drop NaN
2. **Feature Engineering** — combine `transcription` + `description` for richer signal
3. **NLP Pipeline** (all required components):
   - **Tokenization** (NLTK word_tokenize)
   - **Lemmatization** (WordNet with POS-guided)
   - **Entity Extraction via POS Tagging** (noun phrase extraction)
   - **Entity Negation via Dependency Parsing** (spaCy for negation scope detection + visualization)
4. **TF-IDF Vectorization** — tuned parameters:
   - `ngram_range=(1,3)` — trigrams capture "left ventricular hypertrophy", "coronary artery disease"
   - `sublinear_tf=True`, `max_df=0.80`, `min_df=2`
   - `max_features=20000`
5. **Classifier** — Logistic Regression first (`solver='lbfgs'`, `C` tuned via CV), SVM fallback
6. **Evaluation** — accuracy, macro F1, per-class report, confusion matrix

### Key Accuracy Boosters
1. **Description + Transcription fusion** — description is a clean summary, very discriminative
2. **Heading features** — section headings like "COLONOSCOPY", "ECHOCARDIOGRAM" are high-precision
3. **Medical n-grams** — trigrams capture multi-word medical terms
4. **Proper class selection** — avoiding the Surgery overlap trap
5. **No SMOTE** — classes are relatively balanced (224-371 range), SMOTE adds noise

## Proposed Changes

### [NEW] [notebook_final.py](file:///c:/Users/rspin/dev/medical_transcription_classification/notebook_final.py)
Python script implementing the full pipeline: data analysis → NLP → classifier → evaluation. Will be converted to notebook cells the user can copy.

### Output
A complete Jupyter notebook (`notebook_final.ipynb`) with:
- All NLP processing (tokenization, lemmatization, POS tagging, negation detection with dependency visualization)
- TF-IDF + Logistic Regression classifier
- 80%+ accuracy on 5-class problem
- Clear visualizations and evaluation

## Open Questions

> [!IMPORTANT]
> **Class Selection**: Do you want the 5 classes I recommended (Cardiovascular, Orthopedic, Radiology, Gastroenterology, Neurology) — or do you want Surgery included as one of the 5?

> [!NOTE]  
> Including Surgery will cap accuracy around ~65-70% maximum due to its inherent overlap with every other specialty. The 5 I picked can realistically hit 80%+.

## Verification Plan

### Automated Tests
- 5-fold stratified cross-validation on training set
- Hold-out test set evaluation (80/20 split)
- Per-class precision/recall/F1 analysis
- Confusion matrix to identify remaining weak spots

### Iterative Improvement
- Start with baseline (TF-IDF + LR, no NLP) to measure improvement from each step
- Add NLP incrementally and measure impact
- Tune TF-IDF and C parameter via cross-validation
