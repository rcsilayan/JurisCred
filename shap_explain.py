"""
SHAP explanations for the JurisCred NLI (relationship) ensemble and Credibility models.

Supports both standalone execution (loading private repos from Hugging Face Hub via HF_TOKEN
in .env) and direct integration with pre-loaded models from the inference pipeline via
shap_explain_statement(...).

Three explanations, all returned by shap_explain() / shap_explain_statement():
- NLI, per evidence item: SHAP per sentence of the evidence (claim held fixed); per word optional
- credibility, per evidence statement: which retrieved statements drove the verdict (main one)
- credibility, per sentence of the evidence text or of the claim (both optional)
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import shap
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, login
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "0"

# Authenticate with Hugging Face Hub using token from .env (needed for private repos)
HF_TOKEN = os.getenv("HF_TOKEN")
   
if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)

NLI_ENSEMBLE_REPO_ID = os.getenv("NLI_ENSEMBLE_REPO_ID", "RCSCode/JurisCred_NLI_model")
CRED_MODEL_REPO_ID = os.getenv("CRED_MODEL_REPO_ID", "RCSCode/JurisCred_Cred_model")
ENSEMBLE_MANIFEST_FILENAME = "ensemble_config.json"

NLI_ID2LABEL = {0: "support", 1: "contradict", 2: "nei"}
CRED_ID2LABEL = {0: "NON_CREDIBLE", 1: "CREDIBLE"}
MAX_LENGTH = 512
BATCH_SIZE = 16
# The pipeline only calls the credibility model with at least one
# support/contradict evidence item; otherwise it abstains.
MIN_EVIDENCE_FOR_CREDIBILITY = 1


def get_device(preference="cuda"):
    """Defaults to 'cuda' when available, falling back to 'mps' or 'cpu'."""
    pref = (preference or "cuda").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def _infer_precision(device):
    use_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    infer_dtype = torch.bfloat16 if use_bf16 else torch.float32
    return use_bf16, infer_dtype

def _load_seq_cls(repo_or_path, device, dtype, subfolder=None, token=HF_TOKEN):
    """Loads a sequence classification model from HF Hub or local directory with SDPA when supported."""
    is_local = os.path.isdir(str(repo_or_path))
    load_kwargs = {"dtype": dtype}
    if subfolder:
        load_kwargs["subfolder"] = subfolder
    if token and not is_local:
        load_kwargs["token"] = token
    try:
        mdl = AutoModelForSequenceClassification.from_pretrained(
            repo_or_path, attn_implementation="sdpa", **load_kwargs
        )
    except Exception:
        mdl = AutoModelForSequenceClassification.from_pretrained(
            repo_or_path, **load_kwargs
        )
    return mdl.to(device).eval()


def _load_tokenizer(repo_or_path, subfolder=None, token=HF_TOKEN):
    is_local = os.path.isdir(str(repo_or_path))
    tok_kwargs = {}
    if subfolder:
        tok_kwargs["subfolder"] = subfolder
    if token and not is_local:
        tok_kwargs["token"] = token
    return AutoTokenizer.from_pretrained(repo_or_path, **tok_kwargs)


class ModelBundle:
    """Single tokenizer + classifier pair (e.g., Credibility model) with a SHAP-compatible probability function."""

    def __init__(self, repo_or_path, id2label, device, subfolder=None, token=HF_TOKEN):
        self.path = str(repo_or_path)
        self.id2label = id2label
        self.device = device
        self.use_bf16, self.dtype = _infer_precision(device)
        self.tokenizer = _load_tokenizer(repo_or_path, subfolder=subfolder, token=token)
        self.model = _load_seq_cls(repo_or_path, device, self.dtype, subfolder=subfolder, token=token)

    @classmethod
    def from_loaded(cls, model, tokenizer, id2label, device=None):
        """Wraps an already-loaded model and tokenizer without duplicating weights in memory."""
        obj = cls.__new__(cls)
        obj.path = getattr(model, "name_or_path", "preloaded_model")
        obj.id2label = id2label
        obj.device = device or next(model.parameters()).device
        obj.use_bf16, obj.dtype = _infer_precision(obj.device)
        obj.tokenizer = tokenizer
        obj.model = model.eval()
        return obj

    def predict_proba(self, claim, evidence_texts, stage=None):
        """Class probabilities for (claim, evidence) pairs with one fixed claim, shape (n, num_classes)."""
        evidence_texts = [str(t) for t in evidence_texts]
        return self.predict_pairs([claim] * len(evidence_texts), evidence_texts, stage=stage)

    def predict_pairs(self, claims, evidence_texts, stage=None):
        """Class probabilities for (claim, evidence) pairs, shape (n, num_classes)."""
        if len(evidence_texts) == 0:
            return np.zeros((0, len(self.id2label)), dtype=np.float32)

        claims = [str(c).strip() for c in claims]
        evidence_texts = [str(t).strip() for t in evidence_texts]
        out = []

        with torch.inference_mode():
            for start in range(0, len(evidence_texts), BATCH_SIZE):
                batch_claims = claims[start:start + BATCH_SIZE]
                batch_evs = evidence_texts[start:start + BATCH_SIZE]
                enc = self.tokenizer(
                    batch_claims,
                    batch_evs,
                    add_special_tokens=True,
                    return_attention_mask=True,
                    padding=True,
                    pad_to_multiple_of=8,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device, non_blocking=True)
                attention_mask = enc["attention_mask"].to(self.device, non_blocking=True)
                with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.use_bf16):
                    logits = self.model(input_ids, attention_mask=attention_mask).logits
                probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
                out.append(probs)

        return np.concatenate(out, axis=0)


class NLIEnsembleBundle:
    """
    Weighted soft-voting NLI ensemble backed by ensemble_config.json on Hugging Face Hub
    (or pre-loaded NLI_models / NLI_tokenizers from init_models()).
    """

    def __init__(
        self,
        repo_or_path=NLI_ENSEMBLE_REPO_ID,
        id2label=NLI_ID2LABEL,
        device=None,
        manifest_filename=ENSEMBLE_MANIFEST_FILENAME,
        token=HF_TOKEN,
    ):
        self.path = str(repo_or_path)
        self.id2label = id2label
        self.device = device or get_device("cuda")
        self.use_bf16, self.dtype = _infer_precision(self.device)

        if os.path.isdir(self.path):
            manifest_path = os.path.join(self.path, manifest_filename)
        else:
            manifest_path = hf_hub_download(
                repo_id=self.path,
                filename=manifest_filename,
                token=token,
            )

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.members = []
        for spec in manifest["models"]:
            member_repo = spec.get("repo_id", self.path)
            subfolder = spec.get("subfolder")
            mdl = _load_seq_cls(member_repo, self.device, self.dtype, subfolder=subfolder, token=token)
            tok = _load_tokenizer(member_repo, subfolder=subfolder, token=token)
            self.members.append({
                "tag": spec.get("tag", subfolder or member_repo),
                "model": mdl,
                "tokenizer": tok,
                "weight": float(spec["weight"]),
                "uses_stage_prefix": bool(spec.get("uses_stage_prefix", False)),
            })

    @classmethod
    def from_loaded(cls, nli_models, nli_tokenizers, id2label=NLI_ID2LABEL, device=None):
        """Wraps already-loaded NLI ensemble entries and tokenizers without duplicating VRAM."""
        obj = cls.__new__(cls)
        obj.path = "preloaded_nli_ensemble"
        obj.id2label = id2label
        obj.device = device or next(nli_models[0]["model"].parameters()).device
        obj.use_bf16, obj.dtype = _infer_precision(obj.device)
        obj.members = []
        for entry, tok in zip(nli_models, nli_tokenizers):
            obj.members.append({
                "tag": entry.get("tag", "member"),
                "model": entry["model"].eval(),
                "tokenizer": tok,
                "weight": float(entry["weight"]),
                "uses_stage_prefix": bool(entry.get("uses_stage_prefix", False)),
            })
        return obj

    @property
    def tokenizer(self):
        """Exposes primary member tokenizer for SHAP word_masker compatibility."""
        return self.members[0]["tokenizer"]

    def predict_proba(self, claim, evidence_texts, stage=None):
        """Weighted ensemble probabilities for (claim, evidence) pairs with one fixed claim."""
        evidence_texts = [str(t) for t in evidence_texts]
        return self.predict_pairs([claim] * len(evidence_texts), evidence_texts, stage=stage)

    def predict_pairs(self, claims, evidence_texts, stage=None):
        """Weighted soft-voting probabilities across all NLI ensemble members, shape (n, 3)."""
        n = len(evidence_texts)
        if n == 0:
            return np.zeros((0, len(self.id2label)), dtype=np.float32)

        raw_claims = [str(c).strip() for c in claims]
        has_stage = stage is not None and str(stage).strip() and str(stage).lower() != "nan"
        stage_prefix = f"[{str(stage).strip()}] " if has_stage else ""
        stage_claims = [f"{stage_prefix}{c}" if has_stage else c for c in raw_claims]
        clean_evs = [str(t).strip() for t in evidence_texts]

        blended_probs = torch.zeros((n, len(self.id2label)), dtype=torch.float32)

        with torch.inference_mode():
            for member in self.members:
                c_list = stage_claims if member["uses_stage_prefix"] else raw_claims
                tok = member["tokenizer"]
                mdl = member["model"]
                weight = member["weight"]

                member_chunks = []
                for start in range(0, n, BATCH_SIZE):
                    enc = tok(
                        c_list[start:start + BATCH_SIZE],
                        clean_evs[start:start + BATCH_SIZE],
                        add_special_tokens=True,
                        return_attention_mask=True,
                        padding=True,
                        pad_to_multiple_of=8,
                        truncation=True,
                        max_length=MAX_LENGTH,
                        return_tensors="pt",
                    )
                    input_ids = enc["input_ids"].to(self.device, non_blocking=True)
                    attention_mask = enc["attention_mask"].to(self.device, non_blocking=True)
                    with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.use_bf16):
                        logits = mdl(input_ids, attention_mask=attention_mask).logits
                    member_chunks.append(F.softmax(logits.float(), dim=-1).cpu())

                blended_probs += weight * torch.cat(member_chunks, dim=0)

        return blended_probs.numpy()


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
ABBREVIATIONS = (
    "Mr.", "Mrs.", "Ms.", "Dr.", "Jr.", "Sr.", "Atty.", "Hon.", "Engr.", "Sps.", "St.",
    "vs.", "Inc.", "Co.", "Corp.", "Ltd.",
)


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


def load_models(
    device="cuda",
    nli_repo_id=NLI_ENSEMBLE_REPO_ID,
    cred_repo_id=CRED_MODEL_REPO_ID,
    token=HF_TOKEN,
):
    dev = get_device(device)
    return {
        "nli": NLIEnsembleBundle(nli_repo_id, NLI_ID2LABEL, dev, token=token),
        "cred": ModelBundle(cred_repo_id, CRED_ID2LABEL, dev, token=token),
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
    return (
        [{"text": t.strip(), "shap": float(v)} for t, v in zip(list(exp.data[0]), values)],
        float(exp.base_values[0][class_idx]),
    )


def explain_pair(bundle, claim, evidence_text, max_evals=500, explain_class=None, unit="sentence", stage=None):
    """
    Explain one (claim, evidence_text) prediction by masking parts of the evidence text.

    unit: "sentence" (default) or "word".
    explain_class: label name or index to explain; None explains the predicted class.
    Returns a JSON-serialisable dict.
    """
    evidence_text = str(evidence_text)
    probs = bundle.predict_proba(claim, [evidence_text], stage=stage)[0]
    predicted_idx = int(np.argmax(probs))
    class_idx = resolve_class(bundle, probs, explain_class)

    segments, base_value = explain_text(
        bundle,
        lambda texts: bundle.predict_proba(claim, list(texts), stage=stage),
        evidence_text,
        class_idx,
        unit,
        max_evals,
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
        f,
        shap.maskers.Independent(np.zeros((1, n))),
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
        bundle,
        lambda texts: bundle.predict_pairs(list(texts), [evidence_text] * len(texts)),
        claim,
        class_idx,
        unit,
        max_evals,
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


def shap_explain(
    claim,
    evidence_items,
    models=None,
    max_evals=500,
    explain_class=None,
    device="cuda",
    token_level_credibility=True,
    claim_level_credibility=False,
    unit="sentence",
    stage=None,
):
    """
    claim: the 'Question: ... Answer: ...' string being assessed.
    evidence_items: list of retrieved evidence strings (same format).
    models: result of load_models(); loaded from HF Hub on demand if omitted.
    unit: "sentence" (default) or "word".
    token_level_credibility: also explain the combined credibility evidence text in `unit` pieces.
    claim_level_credibility: also explain the claim for the credibility model (off by default).
    stage: optional examination stage string for stage-prefixed NLI ensemble members.
    """
    models = models or load_models(device)

    nli_results = []
    for evidence in evidence_items:
        result = explain_pair(models["nli"], claim, evidence, max_evals, explain_class, unit, stage=stage)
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


def shap_explain_statement(
    claim,
    evidence_items,
    kept_supporting,
    kept_contradicting,
    NLI_model,
    NLI_tokenizer,
    Cred_model,
    Cred_tokenizer,
    stage=None,
    max_evals=500,
    explain_class=None,
    token_level_credibility=True,
    claim_level_credibility=False,
    unit="sentence",
):
    """
    Direct bridge for assess_statement(..., explain=True): reuses the already-loaded
    NLI ensemble and Credibility model without duplicating weights in VRAM, and explains
    the exact post-truncation supporting/contradicting items passed to Credibility.
    """
    nli_bundle = (
        NLIEnsembleBundle.from_loaded(NLI_model, NLI_tokenizer, NLI_ID2LABEL)
        if isinstance(NLI_model, list)
        else ModelBundle.from_loaded(NLI_model, NLI_tokenizer, NLI_ID2LABEL)
    )
    cred_bundle = ModelBundle.from_loaded(Cred_model, Cred_tokenizer, CRED_ID2LABEL)

    nli_results = []
    for evidence in evidence_items:
        result = explain_pair(nli_bundle, claim, evidence, max_evals, explain_class, unit, stage=stage)
        result["relationship"] = result["predicted_label"]
        nli_results.append(result)

    kept_labelled = [(e, "support") for e in kept_supporting] + [
        (e, "contradict") for e in kept_contradicting
    ]
    evidence_text, n_evidence = build_credibility_evidence(kept_labelled)

    credibility = None
    credibility_evidence_level = None
    credibility_claim_tokens = None
    if n_evidence >= MIN_EVIDENCE_FOR_CREDIBILITY:
        if token_level_credibility:
            credibility = explain_pair(cred_bundle, claim, evidence_text, max_evals, explain_class, unit)
        credibility_evidence_level = explain_evidence_level(
            cred_bundle, claim, kept_labelled, explain_class, max_evals
        )
        if claim_level_credibility:
            credibility_claim_tokens = explain_claim_tokens(
                cred_bundle, claim, evidence_text, max_evals, explain_class, unit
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