"""
Run shap_explain on rows of excel/assess_pipeline.xlsx using the annotated evidence
(no FAISS retrieval, so the Docs/ transcripts are not needed).

Usage: python run_assess_sample.py [rows_per_label=3] [max_evals=200]
Writes excel/shap_sample_output.json (gitignored folder).
"""
import ast
import json
import sys
import time

import pandas as pd

import shap_explain as se

PER_LABEL = int(sys.argv[1]) if len(sys.argv) > 1 else 3
MAX_EVALS = int(sys.argv[2]) if len(sys.argv) > 2 else 200


def fmt(e):
    return f"Question: {e.get('Q', '')} Answer: {e.get('A', '')}".strip()


df = pd.read_excel("excel/assess_pipeline.xlsx")
for col in ("supporting_evidence", "contradicting_evidence"):
    df[col] = df[col].apply(ast.literal_eval)
df["n_evidence"] = df.supporting_evidence.apply(len) + df.contradicting_evidence.apply(len)

sample = pd.concat([
    df[(df.credibility_label == lab) & (df.n_evidence >= 2)].sample(PER_LABEL, random_state=0)
    for lab in (0, 1)
])

models = se.load_models("cpu")
records = []
for idx, row in sample.iterrows():
    claim = f"Question: {row['question']} Answer: {row['answer']}"
    items = [(fmt(e), "support") for e in row.supporting_evidence] + \
            [(fmt(e), "contradict") for e in row.contradicting_evidence]
    t0 = time.time()
    out = se.shap_explain(claim, [text for text, _ in items], models=models, max_evals=MAX_EVALS,
                          token_level_credibility=False)
    ev = out["credibility_evidence_level"]
    cred = ev["predicted_label"] if ev else None
    print(f"\nrow {idx} witness={row.witness_id} true={'CREDIBLE' if row.credibility_label else 'NON_CREDIBLE'} "
          f"pred={cred} abstained={out['abstained']} ({time.time() - t0:.0f}s)")
    for (_, annotated), nli in zip(items, out["nli"]):
        print(f"   NLI annotated={annotated:10s} predicted={nli['predicted_label']:10s} "
              f"p={max(nli['probabilities'].values()):.2f}")
    if ev:
        print(f"   credibility, evidence level (explaining {ev['explained_label']}, "
              f"p={ev['probabilities'][ev['explained_label']]:.2f}, base={ev['base_value']:.2f}):")
        for it in ev["items"]:
            print(f"      {it['shap']:+.3f} [{it['relationship']}] {it['evidence'][:60]}")
    records.append({"row": int(idx), "true_label": int(row.credibility_label),
                    "annotated": [a for _, a in items], "result": out})

with open("excel/shap_sample_output.json", "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)
print("\nSaved excel/shap_sample_output.json")
