"""
Smoke test for shap_explain.py. Run with: python test_shap_explain.py

Checks, per model:
  1. SHAP additivity: base_value + sum(token SHAP) == model probability of the explained class.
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


def check(name, bundle, claim, evidence, max_evals):
    result = se.explain_pair(bundle, claim, evidence, max_evals=max_evals)
    json.dumps(result)  # must serialise
    # SHAP's masker rebuilds the text with whitespace collapsed, so base + sum(shap) must equal the
    # model output on that collapsed text exactly; the gap to the original text is reported, not failed.
    class_idx = {v: k for k, v in bundle.id2label.items()}[result["explained_label"]]
    collapsed_prob = float(bundle.predict_proba(claim, [" ".join(evidence.split())])[0][class_idx])
    gap = abs(result["output_value"] - collapsed_prob)
    pipeline_label = pipeline_style_label(bundle, claim, evidence)
    ok_add = gap < 1e-3 and result["additivity_gap"] < 0.02
    ok_label = pipeline_label == result["predicted_label"]
    top = sorted(result["tokens"], key=lambda t: abs(t["shap"]), reverse=True)[:5]
    print(f"[{name}] predicted={result['predicted_label']} probs={result['probabilities']}")
    print(f"  additivity gap vs collapsed text={gap:.2e}, vs original text={result['additivity_gap']:.2e} -> {'OK' if ok_add else 'FAIL'}")
    print(f"  pipeline label={pipeline_label} -> {'OK' if ok_label else 'FAIL'}")
    print(f"  top tokens: {[(t['token'], round(t['shap'], 3)) for t in top]}")
    return ok_add and ok_label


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
    """Claim-token SHAP: exact against the whitespace-collapsed claim, and the same label as the pipeline."""
    result = se.explain_claim_tokens(bundle, CLAIM, CRED_EVIDENCE, max_evals=200)
    json.dumps(result)
    cls = {v: k for k, v in bundle.id2label.items()}[result["explained_label"]]
    collapsed = float(bundle.predict_pairs([" ".join(CLAIM.split())], [CRED_EVIDENCE])[0][cls])
    gap = abs(result["output_value"] - collapsed)
    ok_add = gap < 1e-3 and result["additivity_gap"] < 0.02
    ok_label = pipeline_style_label(bundle, CLAIM, CRED_EVIDENCE) == result["predicted_label"]
    top = sorted(result["tokens"], key=lambda t: abs(t["shap"]), reverse=True)[:5]
    print(f"[cred claim tokens] predicted={result['predicted_label']} base={result['base_value']:.2f} "
          f"gap vs collapsed claim={gap:.2e}, vs original={result['additivity_gap']:.2e} -> "
          f"{'OK' if ok_add and ok_label else 'FAIL'}")
    print(f"  top claim tokens: {[(t['token'].strip(), round(t['shap'], 3)) for t in top]}")
    return ok_add and ok_label


def check_multibyte(bundle):
    """Multi-byte characters (the peso sign) must survive SHAP's text rebuild: gap must be ~0."""
    evidence = "Question: Who withdrew the ₱30,000 on August 12 shown in Exhibit D? Answer: I did, sir."
    result = se.explain_pair(bundle, CLAIM, evidence, max_evals=100)
    json.dumps(result)
    ok = result["additivity_gap"] < 1e-6 and any("₱" in t["token"] for t in result["tokens"])
    print(f"[multi-byte text] additivity gap={result['additivity_gap']:.2e}, "
          f"peso sign kept in tokens={any(chr(0x20b1) in t['token'] for t in result['tokens'])} -> {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    models = se.load_models("cpu")
    results = [
        check("nli", models["nli"], CLAIM, EVIDENCE[0], max_evals=200),
        check("cred", models["cred"], CLAIM, CRED_EVIDENCE, max_evals=300),
    ]

    results.append(check_multibyte(models["nli"]))
    results.append(check_evidence_level(models["cred"]))
    results.append(check_claim_level(models["cred"]))

    abstain = se.shap_explain(CLAIM, [], models=models, max_evals=100)
    json.dumps(abstain)
    ok_abstain = abstain["abstained"] and abstain["credibility"] is None
    print(f"[abstain] no evidence -> abstained={abstain['abstained']} -> {'OK' if ok_abstain else 'FAIL'}")
    results.append(ok_abstain)

    print("\nALL PASSED" if all(results) else "\nSOME CHECKS FAILED")
