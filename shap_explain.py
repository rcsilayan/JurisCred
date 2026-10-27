"""
SHAP explanations for the JurisCred NLI (relationship) and credibility models.

Standalone on purpose: it does not import JurisCred_architecture.py (which
loads the embedding model and forces HF offline mode at import time). The
label maps and the 512-token claim/evidence pair encoding mirror that file so
the explanations describe the same models the pipeline runs.

Three explanations, all returned by shap_explain():
  - NLI, per evidence item: SHAP per sentence of the evidence (claim held fixed); per word optional
  - credibility, per evidence statement: which retrieved statements drove the verdict (main one)
  - credibility, per sentence of the evidence text or of the claim (both optional)

Usage, the output format, which model folders to use and known quirks: see SHAP_README.md.
"""
import json
import os
import re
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
        # transformers treats a missing local folder as a Hugging Face repo id and fails with a
        # confusing "Repo id must use alphanumeric chars" error, so check the folder first
        if not (Path(path) / "config.json").is_file():
            raise FileNotFoundError(
                f"Model folder not found or incomplete: {path} (needs config.json, model.safetensors "
                "and the tokenizer files). Put the model in models/NLI_Model and "
                "models/Credibility_Model, or set NLI_MODEL_PATH / CRED_MODEL_PATH. See SHAP_README.md."
            )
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


# A sentence ends after . ? ! (or at a line break), and "Answer:" always starts a new one so the
# question and the answer are scored separately.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.?!])\s+|\s+(?=Answer:)|\n+")
ABBREVIATIONS = ("Mr.", "Mrs.", "Ms.", "Dr.", "Jr.", "Sr.", "Atty.", "Hon.", "Engr.", "Sps.", "St.",
                 "vs.", "Inc.", "Co.", "Corp.", "Ltd.")


def split_sentences(text):
    """
    Split text into sentences whose concatenation is exactly `text` (each keeps its trailing
    whitespace). Does not split after common abbreviations ("Mr.", "Atty.") or after "No." when a
    number follows ("No. 13"), so those stay inside their sentence.
    """
    parts, start = [], 0
    for m in SENTENCE_BOUNDARY.finditer(text):
        piece = text[start:m.end()].rstrip()
        rest = text[m.end():]
        if not rest.startswith("Answer:") and (
            piece.endswith(ABBREVIATIONS) or (piece.endswith("No.") and rest[:1].isdigit())
        ):
            continue
        parts.append(text[start:m.end()])
        start = m.end()
    parts.append(text[start:])
    return [p for p in parts if p]


def explain_segments(predict, segments, class_idx, max_evals=500):
    """
    SHAP over text segments (sentences): each segment is one feature and masking it removes it.
    predict(list_of_texts) -> probabilities. Exact Shapley values for up to 10 segments.
    Returns (shap values for class_idx, base value = output with every segment removed).
    """
    n = len(segments)

    def f(masks):
        return predict(["".join(s for s, keep in zip(segments, m) if keep > 0.5) for m in np.asarray(masks)])

    explainer = shap.Explainer(
        f, shap.maskers.Independent(np.zeros((1, n))), algorithm="exact" if n <= 10 else "permutation"
    )
    exp = explainer(np.ones((1, n)), max_evals=max(max_evals, 2 ** n if n <= 10 else 2 * n + 1))
    return exp.values[0][:, class_idx], float(exp.base_values[0][class_idx])


def load_models(device="cpu"):
    dev = get_device(device)
    return {
        "nli": ModelBundle(NLI_MODEL_PATH, NLI_ID2LABEL, dev),
        "cred": ModelBundle(CRED_MODEL_PATH, CRED_ID2LABEL, dev),
    }


def resolve_class(bundle, probs, explain_class):
    """Index of the class to explain: the predicted one by default, or a label name / index."""
    if explain_class is None:
        return int(np.argmax(probs))
    if isinstance(explain_class, str):
        return {v: k for k, v in bundle.id2label.items()}[explain_class]
    return int(explain_class)


def explain_text(bundle, predict, text, class_idx, unit, max_evals):
    """
    SHAP over one text whose other half of the pair is held fixed inside predict(list_of_texts).
    unit "sentence": sentence features, exact rebuild. unit "word": SHAP's text masker over
    whitespace words (rebuilds newlines as spaces, which additivity_gap then reports).
    Returns (segments [{"text", "shap"}], base_value).
    """
    if unit == "sentence":
        segments = split_sentences(text)
        values, base_value = explain_segments(predict, segments, class_idx, max_evals)
        return [{"text": s.strip(), "shap": float(v)} for s, v in zip(segments, values)], base_value
    if unit != "word":
        raise ValueError(f"unit must be 'sentence' or 'word', not {unit!r}")
    explainer = shap.Explainer(
        predict, word_masker(bundle), output_names=[bundle.id2label[i] for i in range(len(bundle.id2label))]
    )
    exp = explainer([text], max_evals=max_evals)
    values = exp.values[0][:, class_idx]
    return ([{"text": t.strip(), "shap": float(v)} for t, v in zip(list(exp.data[0]), values)],
            float(exp.base_values[0][class_idx]))


def explain_pair(bundle, claim, evidence_text, max_evals=500, explain_class=None, unit="sentence"):
    """
    Explain one (claim, evidence_text) prediction by masking parts of the evidence text.

    unit: "sentence" (default) or "word".
    explain_class: label name or index to explain; None explains the predicted class.
    Returns a JSON-serialisable dict.
    """
    evidence_text = str(evidence_text)
    probs = bundle.predict_proba(claim, [evidence_text])[0]
    predicted_idx = int(np.argmax(probs))
    class_idx = resolve_class(bundle, probs, explain_class)

    segments, base_value = explain_text(
        bundle, lambda texts: bundle.predict_proba(claim, list(texts)), evidence_text, class_idx, unit, max_evals
    )
    output_value = float(base_value + sum(s["shap"] for s in segments))
    return {
        "claim": claim,
        "evidence": evidence_text,
        "predicted_label": bundle.id2label[predicted_idx],
        "probabilities": {bundle.id2label[i]: float(p) for i, p in enumerate(probs)},
        "explained_label": bundle.id2label[class_idx],
        "unit": unit,
        "base_value": base_value,  # model output with all of the evidence text masked
        "output_value": output_value,
        # 0 for sentences; for words, the difference caused by SHAP rebuilding newlines as spaces
        "additivity_gap": abs(output_value - float(probs[class_idx])),
        "segments": segments,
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


def explain_claim_tokens(bundle, claim, evidence_text, max_evals=500, explain_class=None, unit="sentence"):
    """
    SHAP on the *claim* for the credibility model, with the evidence text held fixed: which
    sentences (or words) of the claim drive the verdict. The evidence-level explanation shows
    the evidence side. unit: "sentence" (default) or "word".
    """
    claim = str(claim)
    probs = bundle.predict_pairs([claim], [evidence_text])[0]
    predicted_idx = int(np.argmax(probs))
    class_idx = resolve_class(bundle, probs, explain_class)

    segments, base_value = explain_text(
        bundle, lambda texts: bundle.predict_pairs(list(texts), [evidence_text] * len(texts)),
        claim, class_idx, unit, max_evals,
    )
    output_value = float(base_value + sum(seg["shap"] for seg in segments))
    return {
        "claim": claim,
        "evidence": evidence_text,
        "predicted_label": bundle.id2label[predicted_idx],
        "probabilities": {bundle.id2label[i]: float(p) for i, p in enumerate(probs)},
        "explained_label": bundle.id2label[class_idx],
        "unit": unit,
        "base_value": base_value,  # model output with all of the claim masked
        "output_value": output_value,
        "additivity_gap": abs(output_value - float(probs[class_idx])),
        "segments": segments,
    }


def shap_explain(claim, evidence_items, models=None, max_evals=500, explain_class=None, device="cpu",
                 token_level_credibility=True, claim_level_credibility=False, unit="sentence"):
    """
    claim: the 'Question: ... Answer: ...' string being assessed.
    evidence_items: list of retrieved evidence strings (same format).
    models: result of load_models(); loaded on demand if omitted (pass it in for repeated calls).
    unit: "sentence" (default) or "word": the pieces the NLI, credibility-text and claim
        explanations are scored in. The evidence-level explanation is always per statement.
    token_level_credibility: also explain the combined credibility evidence text in `unit` pieces.
    claim_level_credibility: also explain the claim for the credibility model (off by default).

    Returns {"claim", "nli": [per-evidence explanation + relationship],
             "credibility": explanation of the combined evidence text or None (also None if disabled),
             "credibility_evidence_level": per-statement explanation or None,
             "credibility_claim_tokens": explanation of the claim or None (also None if disabled),
             "abstained": bool}.
    """
    models = models or load_models(device)

    nli_results = []
    for evidence in evidence_items:
        result = explain_pair(models["nli"], claim, evidence, max_evals, explain_class, unit)
        result["relationship"] = result["predicted_label"]
        nli_results.append(result)

    labelled = [(r["evidence"], r["relationship"]) for r in nli_results]
    evidence_text, n_evidence = build_credibility_evidence(labelled)
    credibility = None
    credibility_evidence_level = None
    credibility_claim_tokens = None
    if n_evidence >= MIN_EVIDENCE_FOR_CREDIBILITY:
        if token_level_credibility:
            credibility = explain_pair(models["cred"], claim, evidence_text, max_evals, explain_class, unit)
        credibility_evidence_level = explain_evidence_level(
            models["cred"], claim, labelled, explain_class, max_evals
        )
        if claim_level_credibility:
            credibility_claim_tokens = explain_claim_tokens(
                models["cred"], claim, evidence_text, max_evals, explain_class, unit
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
