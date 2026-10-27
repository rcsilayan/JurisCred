"""
Smoke test for shap_explain.py. Run with: python test_shap_explain.py

Checks, per model:
  1. SHAP additivity: base_value + sum(SHAP) == model probability of the explained class, and\n     per-sentence scores equal brute-force Shapley values.
  2. Agreement with the pipeline's own method (pad to max_length=512, argmax) on the predicted label.
  3. The result is JSON-serialisable.
Also exercises the abstain path (fewer than 2 support/contradict items).
"""
import json

import torch

import shap_explain as se

CLAIM = "Question: Mr. Witness, is he still your driver? Answer: Yes, your honor"
EVIDENCE = [
    "Question: Who drove the tricycle that day? Answer: My driver did.",
    "Question: Did you hire him? Answer: Yes, I hired him last year.",
]
CRED_EVIDENCE = (
    "Supporting evidence:\n"
    "Question: Who drove the tricycle that day? Answer: My driver did.\n"
    "Contradicting evidence:\n"
    "Question: Did you fire him? Answer: Yes, I let him go in March.\n"
)


def pipeline_style_label(bundle, claim, evidence):
    """Mirror JurisCred_architecture.tokenize_inputs + argmax (pad to 512)."""
    enc = bundle.tokenizer(
        claim.strip(), evidence.strip(),
        add_special_tokens=True, return_attention_mask=True,
        padding="max_length", truncation=True, max_length=se.MAX_LENGTH, return_tensors="pt",
    )
    with torch.no_grad():
        logits = bundle.model(
            enc["input_ids"].to(bundle.device), attention_mask=enc["attention_mask"].to(bundle.device)
        ).logits
    return bundle.id2label[int(torch.argmax(logits, dim=1))]


def brute_force_shapley(value, n):
    """Exact Shapley values by enumerating every subset; value(set_of_kept_indices) -> float."""
    from itertools import combinations
    from math import factorial
    phi = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        total = 0.0
        for k in range(n):
            for sub in combinations(others, k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                total += w * (value(set(sub) | {i}) - value(set(sub)))
        phi.append(total)
    return phi


def check(name, bundle, claim, evidence, max_evals, unit="sentence"):
    result = se.explain_pair(bundle, claim, evidence, max_evals=max_evals, unit=unit)
    json.dumps(result)  # must serialise
    class_idx = {v: k for k, v in bundle.id2label.items()}[result["explained_label"]]
    if unit == "sentence":
        # sentences are rebuilt exactly, so base + sum(shap) must equal the model output on the
        # original text, and the scores must equal brute-force Shapley values over the sentences
        pieces = se.split_sentences(evidence)
        brute = brute_force_shapley(
            lambda keep: float(bundle.predict_proba(claim, ["".join(pieces[i] for i in sorted(keep))])[0][class_idx]),
            len(pieces))
        diff = max(abs(a - b) for a, b in zip(brute, [seg["shap"] for seg in result["segments"]]))
        ok_add = result["additivity_gap"] < 1e-5 and diff < 1e-5
        detail = f"gap={result['additivity_gap']:.2e}, max diff vs brute-force Shapley={diff:.2e}"
    else:
        # the word masker rebuilds newlines as spaces: exact against the collapsed text
        collapsed = float(bundle.predict_proba(claim, [" ".join(evidence.split())])[0][class_idx])
        gap = abs(result["output_value"] - collapsed)
        ok_add = gap < 1e-3 and result["additivity_gap"] < 0.02
        detail = f"gap vs collapsed text={gap:.2e}, vs original={result['additivity_gap']:.2e}"
    pipeline_label = pipeline_style_label(bundle, claim, evidence)
    ok_label = pipeline_label == result["predicted_label"]
    top = sorted(result["segments"], key=lambda t: abs(t["shap"]), reverse=True)[:4]
    print(f"[{name}, per {unit}] predicted={result['predicted_label']} ({max(result['probabilities'].values()):.2f})")
    print(f"  additivity: {detail} -> {'OK' if ok_add else 'FAIL'}")
    print(f"  pipeline label={pipeline_label} -> {'OK' if ok_label else 'FAIL'}")
    print(f"  strongest: {[(t['text'][:40], round(t['shap'], 3)) for t in top]}")
    return ok_add and ok_label


def check_sentence_split():
    """Sentence splitting keeps abbreviations and exhibit numbers together and rebuilds text exactly."""
    cases = {
        "Question: Mr. Witness, did you sign it? Answer: Yes. It was May 3.": 3,
        "Question: In Question No. 13, did you say that? Answer: No. I never said that.": 3,
        "Question: Did Atty. Cruz sign? Answer: Yes, sir.": 2,
        "Supporting evidence:\nQuestion: A? Answer: B.\nContradicting evidence:\n": 4,
    }
    ok = all(len(se.split_sentences(t)) == n and "".join(se.split_sentences(t)) == t for t, n in cases.items())
    print(f"[sentence split] abbreviations, numbers, exact rebuild -> {'OK' if ok else 'FAIL'}")
    return ok


def check_evidence_level(bundle):
    """Evidence-level SHAP must be exactly additive and equal brute-force Shapley values."""
    from itertools import combinations
    from math import factorial

    labelled = [
        ("Question: Who drove the tricycle that day? Answer: My driver did.", "support"),
        ("Question: Did you hire him? Answer: Yes, I hired him last year.", "support"),
        ("Question: Did you fire him? Answer: Yes, I let him go in March.", "contradict"),
    ]
    result = se.explain_evidence_level(bundle, CLAIM, labelled)
    json.dumps(result)
    cls = {v: k for k, v in bundle.id2label.items()}[result["explained_label"]]

    def value(subset):
        text = se.build_credibility_evidence([labelled[i] for i in sorted(subset)])[0]
        return float(bundle.predict_proba(CLAIM, [text])[0][cls])

    n = len(labelled)
    brute = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        phi = 0.0
        for k in range(n):
            for s in combinations(others, k):
                w = factorial(k) * factorial(n - k - 1) / factorial(n)
                phi += w * (value(set(s) | {i}) - value(set(s)))
        brute.append(phi)

    lib = [it["shap"] for it in result["items"]]
    max_diff = max(abs(a - b) for a, b in zip(lib, brute))
    ok = result["additivity_gap"] < 1e-4 and max_diff < 1e-4
    print(f"[cred evidence-level] predicted={result['predicted_label']} "
          f"additivity gap={result['additivity_gap']:.2e}, max diff vs brute-force Shapley={max_diff:.2e} -> "
          f"{'OK' if ok else 'FAIL'}")
    for it in result["items"]:
        print(f"   {it['shap']:+.3f}  [{it['relationship']}] {it['evidence'][:70]}")
    return ok


def check_claim_level(bundle):
    """Claim SHAP per sentence: exact against the claim, and the same label as the pipeline."""
    result = se.explain_claim_tokens(bundle, CLAIM, CRED_EVIDENCE, max_evals=200)
    json.dumps(result)
    ok_add = result["additivity_gap"] < 1e-5
    ok_label = pipeline_style_label(bundle, CLAIM, CRED_EVIDENCE) == result["predicted_label"]
    print(f"[cred claim, per sentence] predicted={result['predicted_label']} base={result['base_value']:.2f} "
          f"gap={result['additivity_gap']:.2e} -> {'OK' if ok_add and ok_label else 'FAIL'}")
    for t in result["segments"]:
        print(f"   {t['shap']:+.3f}  {t['text'][:70]}")
    return ok_add and ok_label


def check_multibyte(bundle):
    """Word level: the peso sign must survive SHAP's text rebuild (gap ~0)."""
    evidence = "Question: Who withdrew the \u20b130,000 on August 12 shown in Exhibit D? Answer: I did, sir."
    result = se.explain_pair(bundle, CLAIM, evidence, max_evals=100, unit="word")
    json.dumps(result)
    kept = any("\u20b1" in t["text"] for t in result["segments"])
    ok = result["additivity_gap"] < 1e-6 and kept
    print(f"[multi-byte text, per word] additivity gap={result['additivity_gap']:.2e}, "
          f"peso sign kept={kept} -> {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    models = se.load_models("cpu")
    results = [
        check_sentence_split(),
        check("nli", models["nli"], CLAIM, EVIDENCE[0], max_evals=200),
        check("cred evidence text", models["cred"], CLAIM, CRED_EVIDENCE, max_evals=300),
        check("nli", models["nli"], CLAIM, EVIDENCE[0], max_evals=200, unit="word"),
        check_multibyte(models["nli"]),
        check_evidence_level(models["cred"]),
        check_claim_level(models["cred"]),
    ]

    abstain = se.shap_explain(CLAIM, [], models=models, max_evals=100)
    json.dumps(abstain)
    ok_abstain = abstain["abstained"] and abstain["credibility"] is None
    print(f"[abstain] no evidence -> abstained={abstain['abstained']} -> {'OK' if ok_abstain else 'FAIL'}")
    results.append(ok_abstain)

    print("\nALL PASSED" if all(results) else "\nSOME CHECKS FAILED")
