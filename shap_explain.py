"""
Token-level SHAP explanations for the JurisCred NLI (relationship) and
credibility models.

Standalone on purpose: it does not import JurisCred_architecture.py (which
loads the embedding model and forces HF offline mode at import time). The
label maps and the 512-token claim/evidence pair encoding mirror that file so
the explanations describe the same models the pipeline runs.

The claim is held fixed and SHAP masks tokens of the evidence text only.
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
        """Class probabilities for (claim, evidence) pairs, shape (n, num_classes)."""
        evidence_texts = [str(t) for t in evidence_texts]
        out = []
        for start in range(0, len(evidence_texts), BATCH_SIZE):
            batch = evidence_texts[start:start + BATCH_SIZE]
            enc = self.tokenizer(
                [claim] * len(batch), batch,
                add_special_tokens=True,
                padding=True,  # dynamic padding; pipeline pads to 512, which is identical in effect
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                logits = self.model(**enc).logits
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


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

    masker = shap.maskers.Text(bundle.tokenizer)
    explainer = shap.Explainer(
        lambda texts: bundle.predict_proba(claim, list(texts)),
        masker,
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
        "tokens": [{"token": t, "shap": float(v)} for t, v in zip(tokens, values)],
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


def shap_explain(claim, evidence_items, models=None, max_evals=500, explain_class=None, device="cpu"):
    """
    claim: the 'Question: ... Answer: ...' string being assessed.
    evidence_items: list of retrieved evidence strings (same format).
    models: result of load_models(); loaded on demand if omitted (pass it in for repeated calls).

    Returns {"claim", "nli": [per-evidence explanation + label], "credibility": explanation or None,
             "abstained": bool}.
    """
    models = models or load_models(device)

    nli_results = []
    for evidence in evidence_items:
        result = explain_pair(models["nli"], claim, evidence, max_evals, explain_class)
        result["relationship"] = result["predicted_label"]
        nli_results.append(result)

    evidence_text, n_evidence = build_credibility_evidence(
        [(r["evidence"], r["relationship"]) for r in nli_results]
    )
    if n_evidence >= MIN_EVIDENCE_FOR_CREDIBILITY:
        credibility = explain_pair(models["cred"], claim, evidence_text, max_evals, explain_class)
        abstained = False
    else:
        credibility = None
        abstained = True

    return {"claim": claim, "nli": nli_results, "credibility": credibility, "abstained": abstained}


if __name__ == "__main__":
    demo = shap_explain(
        "Question: Mr. Witness, is he still your driver? Answer: Yes, your honor",
        ["Question: Who drove the tricycle that day? Answer: My driver did."],
        max_evals=200,
    )
    print(json.dumps(demo, indent=2))
