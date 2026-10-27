"""
Run SHAP explanations on rows of the pipeline's output spreadsheet (assessment.xlsx).

It reads the question, the answer and the saved `NLI` column (the retrieved evidence), so it needs
neither the FAISS indexes nor any change to JurisCred_architecture.py. See SHAP_README.md.

Examples:
  python run_shap_on_output.py --n 6                  # 6 random rows
  python run_shap_on_output.py --only-wrong --n 10    # rows where the pipeline's verdict was wrong
  python run_shap_on_output.py --index 261 991        # specific rows (spreadsheet row numbers)
  python run_shap_on_output.py --n 3 --unit word      # score words instead of sentences
"""
import argparse
import ast
import json
import os
import sys
import time

import pandas as pd

import shap_explain as se

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
# where JurisCred_architecture.py writes its output, then the shared copy of a full run
DEFAULT_INPUTS = ("assessment.xlsx", "excel/pipeline_assessment.xlsx")
parser.add_argument("--input", default=None,
                    help=f"pipeline output spreadsheet (default: the first that exists of {', '.join(DEFAULT_INPUTS)})")
parser.add_argument("--out", default="excel/shap_output.json", help="where to write the JSON")
parser.add_argument("--n", type=int, default=6, help="number of rows to explain (random sample)")
parser.add_argument("--seed", type=int, default=0, help="seed for the random sample")
parser.add_argument("--only-wrong", action="store_true",
                    help="only rows where the pipeline's cred_prediction differs from credibility_label")
parser.add_argument("--index", type=int, nargs="+", help="explain these spreadsheet row numbers instead of sampling")
parser.add_argument("--max-evals", type=int, default=150, help="SHAP evaluation budget per explanation")
parser.add_argument("--token-credibility", action="store_true",
                    help="also explain the combined credibility evidence text (per --unit)")
parser.add_argument("--claim-tokens", action="store_true", help="also explain the claim (credibility model)")
parser.add_argument("--unit", choices=("sentence", "word"), default="sentence",
                    help="score the NLI/claim/evidence-text explanations per sentence (default) or per word")
parser.add_argument("--top", type=int, default=None, help="keep only the N strongest segments in each list")
parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
args = parser.parse_args()


def trim_segments(explanation, top):
    """Keep the `top` segments with the largest |shap| (in their original order) to shrink the JSON."""
    if not explanation or not top or not explanation.get("segments"):
        return
    segments = explanation["segments"]
    keep = {id(t) for t in sorted(segments, key=lambda t: abs(t["shap"]), reverse=True)[:top]}
    explanation["segments"] = [t for t in segments if id(t) in keep]


input_path = args.input or next((p for p in DEFAULT_INPUTS if os.path.exists(p)), None)
if input_path is None:
    sys.exit(f"No pipeline output found (looked for {', '.join(DEFAULT_INPUTS)}). "
             "Run JurisCred_architecture.py first, or pass --input <file>.")
print(f"Reading {input_path}")
df = pd.read_excel(input_path)
df = df.dropna(subset=["NLI"])
if args.index:
    missing = [i for i in args.index if i not in df.index]
    if missing:
        sys.exit(f"Rows {missing} are not in {input_path} ({len(df)} rows with evidence). "
                 "Pass --input to pick another file.")
    df = df.loc[args.index]
else:
    if args.only_wrong:
        wrong = df.cred_prediction.notna() & (
            df.cred_prediction != df.credibility_label.map({1: "CREDIBLE", 0: "NON_CREDIBLE"}))
        df = df[wrong]
    df = df.sample(min(args.n, len(df)), random_state=args.seed)

models = se.load_models(args.device)
records, agree = [], 0
for idx, row in df.iterrows():
    claim = f"Question: {row.question} Answer: {row.answer}".strip()
    items = ast.literal_eval(row.NLI)
    t0 = time.time()
    out = se.shap_explain(
        claim, [e["evidence"] for e in items], models=models, max_evals=args.max_evals,
        token_level_credibility=args.token_credibility, claim_level_credibility=args.claim_tokens,
        unit=args.unit,
    )
    for r in out["nli"]:
        trim_segments(r, args.top)
    trim_segments(out["credibility"], args.top)
    trim_segments(out["credibility_claim_tokens"], args.top)

    evidence_level = out["credibility_evidence_level"]
    mine = evidence_level["predicted_label"] if evidence_level else None
    his = row.cred_prediction if pd.notna(row.cred_prediction) else None
    agree += mine == his
    print(f"row {idx}: true={'CREDIBLE' if row.credibility_label == 1 else 'NON_CREDIBLE'} "
          f"pipeline={his} shap-run={mine} ({time.time() - t0:.0f}s)")
    records.append({
        "row": int(idx),
        "true_label": "CREDIBLE" if row.credibility_label == 1 else "NON_CREDIBLE",
        "pipeline_prediction": his,
        "pipeline_relationships": [e["relationship"] for e in items],
        "explanation": out,
    })

with open(args.out, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)
print(f"\nWrote {len(records)} rows to {args.out}; the models agree with the pipeline's verdict on "
      f"{agree}/{len(records)}. If that is far below 100%, the models in models/ are not the ones "
      f"that produced {input_path} (see SHAP_README.md).")
