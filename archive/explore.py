import pandas as pd
import re

df = pd.read_csv('dataset/mtsamples.csv')
df = df.rename(columns={'medical_specialty': 'specialty'})
df = df.dropna(subset=['transcription', 'specialty'])
df['specialty'] = df['specialty'].str.strip()

out = []
out.append(f"Shape: {df.shape}")

# Top 5 candidates for classification (excluding meta-specialties)
exclude = ['Consult - History and Phy.', 'General Medicine', 
           'SOAP / Chart / Progress Notes', 'Discharge Summary',
           'Office Notes', 'Letters']
filtered = df[~df['specialty'].isin(exclude)]
top5 = filtered['specialty'].value_counts().head(5)
out.append("\nTop 5 specialties for classification:")
for s, c in top5.items():
    out.append(f"  {c:>5}  {s}")
out.append(f"Total: {top5.sum()}")

# Show full sample transcriptions for analysis
for spec in top5.index:
    sub = df[df['specialty'] == spec]
    t = sub.iloc[3]['transcription'] if len(sub) > 3 else sub.iloc[0]['transcription']
    out.append(f"\n{'='*70}")
    out.append(f"SAMPLE: {spec}")
    out.append(f"{'='*70}")
    out.append(t[:800])

# Analyze what makes Surgery vs Orthopedic different
out.append(f"\n\n{'='*70}")
out.append("SURGERY vs ORTHOPEDIC COMPARISON")
out.append(f"{'='*70}")

# Find common words unique to each
from collections import Counter
def get_word_freq(texts):
    words = Counter()
    for t in texts:
        for w in re.findall(r'[a-z]+', t.lower()):
            if len(w) > 3:
                words[w] += 1
    return words

surg_words = get_word_freq(df[df['specialty'] == 'Surgery']['transcription'].tolist())
orth_words = get_word_freq(df[df['specialty'] == 'Orthopedic']['transcription'].tolist())
cardio_words = get_word_freq(df[df['specialty'] == 'Cardiovascular / Pulmonary']['transcription'].tolist())
radio_words = get_word_freq(df[df['specialty'] == 'Radiology']['transcription'].tolist())
neuro_words = get_word_freq(df[df['specialty'] == 'Neurology']['transcription'].tolist())

# Normalize by class size
surg_n = len(df[df['specialty'] == 'Surgery'])
orth_n = len(df[df['specialty'] == 'Orthopedic'])

# Words more frequent in Orthopedic than Surgery (per-doc rate)
out.append("\nWords with highest Orthopedic/Surgery frequency ratio:")
ratios = {}
for w in orth_words:
    if orth_words[w] >= 20:
        orth_rate = orth_words[w] / orth_n
        surg_rate = (surg_words.get(w, 1)) / surg_n
        ratios[w] = orth_rate / surg_rate
for w, r in sorted(ratios.items(), key=lambda x: -x[1])[:30]:
    out.append(f"  {w:25s} orth_rate={orth_words[w]/orth_n:.3f}  surg_rate={surg_words.get(w,0)/surg_n:.3f}  ratio={r:.2f}")

# Words unique to each non-surgery specialty
for name, words, n in [
    ("Cardiovascular", cardio_words, len(df[df['specialty'] == 'Cardiovascular / Pulmonary'])),
    ("Radiology", radio_words, len(df[df['specialty'] == 'Radiology'])),
    ("Neurology", neuro_words, len(df[df['specialty'] == 'Neurology'])),
]:
    out.append(f"\nTop distinctive words for {name}:")
    ratios = {}
    for w in words:
        if words[w] >= 15:
            spec_rate = words[w] / n
            surg_rate = (surg_words.get(w, 1)) / surg_n
            ratios[w] = spec_rate / surg_rate
    for w, r in sorted(ratios.items(), key=lambda x: -x[1])[:15]:
        out.append(f"  {w:25s} rate={words[w]/n:.3f}  surg_rate={surg_words.get(w,0)/surg_n:.3f}  ratio={r:.2f}")

# Check how many Surgery samples contain orthopedic-like keywords
out.append("\n\nSurgery breakdown by sub-type (based on keyword analysis):")
surg_df = df[df['specialty'] == 'Surgery']
ortho_keywords = ['knee', 'shoulder', 'hip', 'fracture', 'joint', 'arthroscop', 'tendon', 'ligament', 'bone']
cardio_keywords = ['heart', 'coronary', 'cardiac', 'artery', 'valve', 'stent', 'catheter']
gastro_keywords = ['colon', 'gastric', 'abdomen', 'bowel', 'appendix', 'hernia', 'gallbladder']
neuro_keywords = ['brain', 'spine', 'spinal', 'cranial', 'neurosurg', 'lumbar', 'cervical']

for name, keywords in [('ortho-like', ortho_keywords), ('cardio-like', cardio_keywords), 
                        ('gastro-like', gastro_keywords), ('neuro-like', neuro_keywords)]:
    mask = surg_df['transcription'].str.lower().apply(
        lambda t: any(k in t for k in keywords)
    )
    out.append(f"  {name}: {mask.sum()} / {len(surg_df)} ({mask.mean()*100:.1f}%)")

# Check description column as potential feature
out.append("\n\nDescription column analysis:")
out.append(f"NaN count: {df['description'].isna().sum()}")
for spec in top5.index:
    sub = df[df['specialty'] == spec]
    descs = sub['description'].dropna()
    if len(descs) > 0:
        out.append(f"\n  {spec} (showing 3 descriptions):")
        for d in descs.iloc[:3]:
            out.append(f"    {d[:120]}")

with open('analysis_output.txt', 'w') as f:
    f.write('\n'.join(out))
print("Analysis written to analysis_output.txt")
