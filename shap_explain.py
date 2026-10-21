"""
SHAP explanations for the JurisCred NLI (relationship) and credibility models.

Standalone on purpose: it does not import JurisCred_architecture.py (which
loads the embedding model and forces HF offline mode at import time). The
label maps and the 512-token claim/evidence pair encoding mirror that file so
the explanations describe the same models the pipeline runs.

Three explanations, all returned by shap_explain():
  - NLI, per evidence item: token-level SHAP on the evidence (claim held fixed)
  - credibility, per evidence statement: which retrieved statements drove the verdict (main one)
  - credibility, token-level on the evidence text or on the claim (both optional)

Usage, the output format, which model folders to use and known quirks: see SHAP_README.md.
"""
import json
import os
from pathlib import Path

import numpy as np
import shap
import torch
from dotenv import load_dotenv
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
NLI_MODEL_PATH = os.getenv("NLI_MODEL_PATH", str(BASE_DIR / "models" / "NLI_Model"))
CRED_MODEL_PATH = os.getenv("CRED_MODEL_PATH", str(BASE_DIR / "models" / "Credibility_Model"))

NLI_ID2LABEL = {0: "support", 1: "contradict", 2: "nei"}
CRED_ID2LABEL = {0: "NON_CREDIBLE", 1: "CREDIBLE"}
MAX_LENGTH = 512
BATCH_SIZE = 16
# The pipeline only calls the credibility model with at least one
# support/contradict evidence item; otherwise it abstains.
MIN_EVIDENCE_FOR_CREDIBILITY = 1


def get_device(preference="cpu"):
    """cpu by default (what the pipeline uses on a Mac); 'cuda' or 'mps' if requested and available."""
    pref = (preference or "cpu").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelBundle:
    """A tokenizer + classifier pair with a probability function SHAP can call."""

    def __init__(self, path, id2label, device):
        self.path = path
        self.id2label = id2label
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(device)
        self.model.eval()

    def predict_proba(self, claim, evidence_texts):
        """Class probabilities for (claim, evidence) pairs with one fixed claim, shape (n, num_classes)."""
        evidence_texts = [str(t) for t in evidence_texts]
        return self.predict_pairs([claim] * len(evidence_texts), evidence_texts)

    def predict_pairs(self, claims, evidence_texts):
        """Class probabilities for (claim, evidence) pairs, shape (n, num_classes)."""
        # strip like JurisCred_architecture.classify_*: a trailing newline alone can flip a near-tie
        claims = [str(c).strip() for c in claims]
        evidence_texts = [str(t).strip() for t in evidence_texts]
        out = []
        for start in range(0, len(evidence_texts), BATCH_SIZE):
            batch = evidence_texts[start:start + BATCH_SIZE]
            enc = self.tokenizer(
                claims[start:start + BATCH_SIZE], batch,
                add_special_tokens=True,
                padding=True,  # dynamic padding; the pipeline pads to 512 (same result up to float noise)
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                logits = self.model(**enc).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


def word_masker(bundle):
    """
    SHAP text masker over whitespace-delimited words. SHAP's default tokenizer-based masker decodes
    byte-level BPE pieces and corrupts multi-byte characters (the peso sign came back as three
    peso signs), so it explained a different text than the model was given. Splitting on
    whitespace rebuilds the text exactly, and the scores are per readable word.
    """
    return shap.maskers.Text(r"\s+", mask_token=bundle.tokenizer.mask_token)


def load_models(device="cpu"):
    dev = get_device(device)
    return {
        "nli": ModelBundle(NLI_MODEL_PATH, NLI_ID2LABEL, dev),
        "cred": ModelBundle(CRED_MODEL_PATH, CRED_ID2LABEL, dev),
    }


def explain_pair(bundle, claim, evidence_text, max_evals=500, explain_class=None):
    """
    Explain one (claim, evidence_text) prediction at token level.

    explain_class: label name or index to explain; None explains the predicted class.
    Returns a JSON-serialisable dict.
    """
    evidence_text = str(evidence_text)
    probs = bundle.predict_proba(claim, [evidence_text])[0]
    predicted_idx = int(np.argmax(probs))

    if explain_class is None:
        class_idx = predicted_idx
    elif isinstance(explain_class, str):
        class_idx = {v: k for k, v in bundle.id2label.items()}[explain_class]
    else:
        class_idx = int(explain_class)

    explainer = shap.Explainer(
        lambda texts: bundle.predict_proba(claim, list(texts)),
        word_masker(bundle),
        output_names=[bundle.id2label[i] for i in range(len(bundle.id2label))],
    )
    exp = explainer([evidence_text], max_evals=max_evals)

    values = exp.values[0][:, class_idx]
    base_value = float(exp.base_values[0][class_idx])
    tokens = list(exp.data[0])

    output_value = float(base_value + values.sum())
    explained_prob = float(probs[class_idx])
    return {
        "claim": claim,
        "evidence": evidence_text,
        "predicted_label": bundle.id2label[predicted_idx],
        "probabilities": {bundle.id2label[i]: float(p) for i, p in enumerate(probs)},
        "explained_label": bundle.id2label[class_idx],
        "base_value": base_value,
        # base_value + sum(shap) is the model output on the masker's rebuilt text, which has
        # newlines collapsed to spaces; the gap below is that difference vs. the original text.
        "output_value": output_value,
        "additivity_gap": abs(output_value - explained_prob),
        "tokens": [{"token": t.strip(), "shap": float(v)} for t, v in zip(tokens, values)],
    }


def build_credibility_evidence(items_with_labels):
    """Same string the pipeline builds: support block then contradict block."""
    supporting = "Supporting evidence:\n"
    contradicting = "Contradicting evidence:\n"
    count = 0
    for evidence, label in items_with_labels:
        if label == "support":
            supporting += evidence.strip() + "\n"
            count += 1
        elif label == "contradict":
            contradicting += evidence.strip() + "\n"
            count += 1
    return supporting + contradicting, count


def explain_evidence_level(bundle, claim, items_with_labels, explain_class=None, max_evals=500):
    """
    Evidence-level SHAP for the credibility model: each support/contradict statement is one
    feature, and "masking" a statement removes it from the evidence text. The text is built with
    build_credibility_evidence, so the full-input output equals the pipeline's own prediction and
    additivity is exact (no tokenizer round trip).

    items_with_labels: [(evidence_text, "support" | "contradict"), ...]; other labels are ignored,
    as the pipeline ignores them.
    """
    items = [(e, l) for e, l in items_with_labels if l in ("support", "contradict")]
    n = len(items)
    if n == 0:
        raise ValueError("evidence-level attribution needs at least one support/contradict item")

    def evidence_for(mask):
        return build_credibility_evidence([it for it, keep in zip(items, mask) if keep])[0]

    def f(masks):
        texts = [evidence_for(m > 0.5) for m in np.asarray(masks)]
        return bundle.predict_proba(claim, texts)

    probs = bundle.predict_proba(claim, [evidence_for([True] * n)])[0]
    predicted_idx = int(np.argmax(probs))
    if explain_class is None:
        class_idx = predicted_idx
    elif isinstance(explain_class, str):
        class_idx = {v: k for k, v in bundle.id2label.items()}[explain_class]
    else:
        class_idx = int(explain_class)

    explainer = shap.Explainer(
        f, shap.maskers.Independent(np.zeros((1, n))),
        algorithm="exact" if n <= 10 else "permutation",
    )
    exp = explainer(np.ones((1, n)), max_evals=max(max_evals, 2 ** n if n <= 10 else 2 * n + 1))
    values = exp.values[0][:, class_idx]
    base_value = float(exp.base_values[0][class_idx])
    output_value = float(base_value + values.sum())

    return {
        "claim": claim,
        "predicted_label": bundle.id2label[predicted_idx],
        "probabilities": {bundle.id2label[i]: float(p) for i, p in enumerate(probs)},
        "explained_label": bundle.id2label[class_idx],
        "base_value": base_value,  # model output with every evidence statement removed
        "output_value": output_value,
        "additivity_gap": abs(output_value - float(probs[class_idx])),
        "items": [
            {"evidence": e, "relationship": l, "shap": float(v)}
            for (e, l), v in zip(items, values)
        ],
    }


def explain_claim_tokens(bundle, claim, evidence_text, max_evals=500, explain_class=None):
    """
    Token-level SHAP on the *claim* for the credibility model, with the evidence text held fixed.
    Shows which words of the claim drive the verdict (the evidence-level explanation shows the
    evidence side). Like explain_pair, the masker rebuilds the claim with whitespace collapsed, so
    base_value + sum(shap) is exact against the collapsed claim; additivity_gap reports the
    difference vs the original claim.
    """
    claim = str(claim)
    probs = bundle.predict_pairs([claim], [evidence_text])[0]
    predicted_idx = int(np.argmax(probs))
    if explain_class is None:
        class_idx = predicted_idx
    elif isinstance(explain_class, str):
        class_idx = {v: k for k, v in bundle.id2label.items()}[explain_class]
    else:
        class_idx = int(explain_class)

    explainer = shap.Explainer(
        lambda texts: bundle.predict_pairs(list(texts), [evidence_text] * len(texts)),
        word_masker(bundle),
        output_names=[bundle.id2label[i] for i in range(len(bundle.id2label))],
    )
    exp = explainer([claim], max_evals=max_evals)
    values = exp.values[0][:, class_idx]
    base_value = float(exp.base_values[0][class_idx])
    output_value = float(base_value + values.sum())

    return {
        "claim": claim,
        "evidence": evidence_text,
        "predicted_label": bundle.id2label[predicted_idx],
        "probabilities": {bundle.id2label[i]: float(p) for i, p in enumerate(probs)},
        "explained_label": bundle.id2label[class_idx],
        "base_value": base_value,  # model output with every claim word masked
        "output_value": output_value,
        "additivity_gap": abs(output_value - float(probs[class_idx])),
        "tokens": [{"token": t.strip(), "shap": float(v)} for t, v in zip(list(exp.data[0]), values)],
    }


def shap_explain(claim, evidence_items, models=None, max_evals=500, explain_class=None, device="cpu",
                 token_level_credibility=True, claim_level_credibility=False):
    """
    claim: the 'Question: ... Answer: ...' string being assessed.
    evidence_items: list of retrieved evidence strings (same format).
    models: result of load_models(); loaded on demand if omitted (pass it in for repeated calls).
    token_level_credibility: also run the (slow, noisy) token-level credibility explanation of the evidence.
    claim_level_credibility: also explain the claim's own words for the credibility model (off by
        default: slow, and on the real sample rows each claim word moved the verdict by under 0.02).

    Returns {"claim", "nli": [per-evidence token-level explanation + relationship],
             "credibility": token-level explanation of the evidence text or None (also None if disabled),
             "credibility_evidence_level": per-statement explanation or None,
             "credibility_claim_tokens": token-level explanation of the claim or None (also None if disabled),
             "abstained": bool}.
    """
    models = models or load_models(device)

    nli_results = []
    for evidence in evidence_items:
        result = explain_pair(models["nli"], claim, evidence, max_evals, explain_class)
        result["relationship"] = result["predicted_label"]
        nli_results.append(result)

    labelled = [(r["evidence"], r["relationship"]) for r in nli_results]
    evidence_text, n_evidence = build_credibility_evidence(labelled)
    credibility = None
    credibility_evidence_level = None
    credibility_claim_tokens = None
    if n_evidence >= MIN_EVIDENCE_FOR_CREDIBILITY:
        if token_level_credibility:
            credibility = explain_pair(models["cred"], claim, evidence_text, max_evals, explain_class)
        credibility_evidence_level = explain_evidence_level(
            models["cred"], claim, labelled, explain_class, max_evals
        )
        if claim_level_credibility:
            credibility_claim_tokens = explain_claim_tokens(
                models["cred"], claim, evidence_text, max_evals, explain_class
            )
        abstained = False
    else:
        abstained = True

    return {
        "claim": claim,
        "nli": nli_results,
        "credibility": credibility,
        "credibility_evidence_level": credibility_evidence_level,
        "credibility_claim_tokens": credibility_claim_tokens,
        "abstained": abstained,
    }


if __name__ == "__main__":
    demo = shap_explain(
        "Question: Mr. Witness, is he still your driver? Answer: Yes, your honor",
        ["Question: Who drove the tricycle that day? Answer: My driver did."],
        max_evals=200,
    )
    print(json.dumps(demo, indent=2))
