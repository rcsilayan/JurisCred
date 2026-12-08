import ast
import json
import math
import os
import re
import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, login
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import shap_explain as se
from tqdm.auto import tqdm
load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "0"

# Authenticate with Hugging Face Hub using token from .env (for private repos)
HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)

# Private Hugging Face Hub Repositories
NLI_ENSEMBLE_REPO_ID = "RCSCode/JurisCred_NLI_model"
CRED_MODEL_REPO_ID = "RCSCode/JurisCred_Cred_model"
ENSEMBLE_MANIFEST_FILENAME = "ensemble_config.json"

# Local directory for caching BGE-M3 FAISS indexes and witness JSONs
FAISS_CACHE_DIR = "./faiss_index_bgem3"
MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LEN = 512
RERANK_MAX_LEN = 256

# Stage-1 / Stage-2 Hybrid Retrieval & RRF parameters
STAGE1_TOP_M = 20
STAGE1_RRF_K = 60
STAGE2_RRF_K = 60

# Removes low-frequency boilerplate words in answers to force BM25 to use more relevant words for ranking
BOILERPLATE_RE = re.compile(r"\b(question|answer|mr|ms|mrs|witness|sir|maam|honor|your|yes|no|po|counsel|atty)\b",flags=re.IGNORECASE)
LAST_SHAP_EXPLANATION = None
def _load_seq_cls(repo_id, device, dtype, subfolder=None, token=HF_TOKEN):
    """Loads a sequence classification model from Hugging Face Hub with SDPA when supported."""
    load_kwargs = {"dtype": dtype}
    if subfolder:
        load_kwargs["subfolder"] = subfolder
    if token:
        load_kwargs["token"] = token
    try:
        mdl = AutoModelForSequenceClassification.from_pretrained(repo_id, attn_implementation="sdpa", **load_kwargs)
    except Exception:
        mdl = AutoModelForSequenceClassification.from_pretrained(repo_id, **load_kwargs)
    return mdl.to(device).eval()

def get_device(preference="cuda"):
    if preference:
        if preference.lower() == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        elif preference.lower() == "cpu":
            return torch.device("cpu")
        else:
            print(f"Preferred device '{preference}' is not available. Falling back to automatic detection.")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

EMBED_DEVICE = get_device("cuda")
USE_BF16 = (EMBED_DEVICE.type == "cuda") and torch.cuda.is_bf16_supported()
INFER_DTYPE = torch.bfloat16 if USE_BF16 else torch.float32
EMBED_MODEL = SentenceTransformer(MODEL_NAME, device=str(EMBED_DEVICE))
_RERANKER_CACHE = {}
_BM25_CACHE = {}

def _get_reranker(device):
    """Caches reranker model and tokenizer to avoid reloading across queries."""
    key = str(device)
    if key not in _RERANKER_CACHE:
        tok = AutoTokenizer.from_pretrained(RERANKER_MODEL_NAME)
        mdl = _load_seq_cls(RERANKER_MODEL_NAME, device, INFER_DTYPE, token=None)
        _RERANKER_CACHE[key] = (tok, mdl)
    return _RERANKER_CACHE[key]

def format_qa_for_embedding(entry):
    """Extracts and linearizes the structured Q&A dictionary into an embedding-ready string."""
    text_val = entry.get("text", "")
    if isinstance(text_val, dict):
        q = str(text_val.get("Q") or "").strip()
        a = str(text_val.get("A") or "").strip()
        return f"Question: {q} Answer: {a}"
    return str(text_val).strip()

def encode_texts(texts):
    """Encodes a list of texts into normalized float32 numpy arrays."""
    with torch.inference_mode(), torch.autocast(device_type=EMBED_DEVICE.type, dtype=INFER_DTYPE, enabled=USE_BF16):
        vectors = EMBED_MODEL.encode(texts,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
    return np.ascontiguousarray(vectors, dtype=np.float32)

def _get_bm25_index(arr):
    """Caches cleaned Okapi BM25 term stats per witness array."""
    cache_key = (id(arr), len(arr))
    if cache_key in _BM25_CACHE:
        return _BM25_CACHE[cache_key]
    docs_tokens = []
    for entry in arr:
        clean = BOILERPLATE_RE.sub(" ", format_qa_for_embedding(entry).lower())
        docs_tokens.append(re.findall(r"[a-z0-9]+", clean))
    N = len(docs_tokens)
    doc_lens = np.array([len(d) for d in docs_tokens], dtype=np.float64)
    avgdl = max(1.0, doc_lens.mean())
    df_counts, tf_list = {}, []
    for d in docs_tokens:
        tf = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        tf_list.append(tf)
        for t in tf:
            df_counts[t] = df_counts.get(t, 0) + 1
    idf = {t: math.log((N - c + 0.5) / (c + 0.5) + 1.0) for t, c in df_counts.items()}
    state = (tf_list, doc_lens, avgdl, idf)
    _BM25_CACHE[cache_key] = state
    return state


def _bm25_rank_indices(query_text, arr, k1=1.5, b=0.75):
    tf_list, doc_lens, avgdl, idf = _get_bm25_index(arr)
    q_terms = re.findall(r"[a-z0-9]+", BOILERPLATE_RE.sub(" ", query_text.lower()))
    scores = np.zeros(len(arr), dtype=np.float32)
    for j, tf_j in enumerate(tf_list):
        dl_j = doc_lens[j]
        sc = 0.0
        for t in q_terms:
            f = tf_j.get(t, 0)
            if f > 0 and t in idf:
                sc += idf[t] * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl_j / avgdl))
        scores[j] = sc
    return np.argsort(-scores)


def get_or_create_knowledge_base(arr, index_path="kb_index.faiss", data_path="kb_data.json"):
    """Loads FAISS index and JSON metadata from disk if they exist; otherwise creates, saves, and returns them."""
    if os.path.exists(index_path) and os.path.exists(data_path):
        print(f"Loading existing FAISS index from {index_path}...")
        index = faiss.read_index(index_path)
        with open(data_path, "r", encoding="utf-8") as f:
            stored_arr = json.load(f)
        return index, stored_arr
    print("Creating new FAISS index...")
    if os.path.dirname(index_path):
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
    if os.path.dirname(data_path):
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
    texts = [format_qa_for_embedding(entry) for entry in arr]
    vectors = encode_texts(texts)
    if not isinstance(vectors, np.ndarray):
        vectors = np.array(vectors)
    vectors = vectors.astype(np.float32)
    faiss.normalize_L2(vectors)
    vector_dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(vector_dimension)
    index.add(vectors)
    faiss.write_index(index, index_path)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)
    print(f"Index saved to {index_path} and data saved to {data_path}")
    return index, arr


def search_knowledge_base(index, query, arr, top_k=3):
    """
    Two-stage hybrid retrieval:
      Stage 1: BGE-M3 FAISS + Cleaned Okapi BM25 -> RRF -> top-20 non-self candidates
      Stage 2: bge-reranker-v2-m3 cross-encoder + Stage-1 RRF -> top_k candidates
    """
    if isinstance(query, dict):
        query_text = f"Question: {str(query.get('Q') or '').strip()} Answer: {str(query.get('A') or '').strip()}"
    else:
        query_text = str(query).strip()
    # Stage 1A: Dense BGE-M3 ranking across full witness KB
    query_vector = encode_texts([query_text])
    faiss.normalize_L2(query_vector)
    n_total = min(len(arr), index.ntotal)
    _, dense_indices = index.search(query_vector, n_total)
    dense_ranked = []
    seen = {query_text}
    for idx in dense_indices[0]:
        if 0 <= idx < len(arr):
            cand_str = format_qa_for_embedding(arr[idx])
            if cand_str not in seen:
                seen.add(cand_str)
                dense_ranked.append(int(idx))
    # Stage 1B: Cleaned BM25 ranking across full witness KB
    bm25_indices = _bm25_rank_indices(query_text, arr)
    bm25_ranked = []
    seen_b = {query_text}
    for idx in bm25_indices:
        cand_str = format_qa_for_embedding(arr[idx])
        if cand_str not in seen_b:
            seen_b.add(cand_str)
            bm25_ranked.append(int(idx))
    # Stage-1 RRF (k=60) -> top-20 candidates
    s1_scores = {}
    for r, idx in enumerate(dense_ranked, 1):
        s1_scores[idx] = s1_scores.get(idx, 0.0) + 1.0 / (STAGE1_RRF_K + r)
    for r, idx in enumerate(bm25_ranked, 1):
        s1_scores[idx] = s1_scores.get(idx, 0.0) + 1.0 / (STAGE1_RRF_K + r)
    stage1_idxs = [idx for idx, _ in sorted(s1_scores.items(), key=lambda x: -x[1])][:STAGE1_TOP_M]
    if not stage1_idxs:
        return np.array([[]], dtype=np.float32), []
    rr_tok, rr_mdl = _get_reranker(EMBED_DEVICE)
    cand_texts = [format_qa_for_embedding(arr[idx]) for idx in stage1_idxs]
    rr_inputs = rr_tok([query_text] * len(cand_texts),cand_texts,add_special_tokens=True,padding=True,pad_to_multiple_of=8,truncation=True,max_length=RERANK_MAX_LEN,return_tensors="pt")
    rr_inputs = {k: v.to(EMBED_DEVICE, non_blocking=True) for k, v in rr_inputs.items()}
    with torch.inference_mode(), torch.autocast(device_type=EMBED_DEVICE.type, dtype=INFER_DTYPE, enabled=USE_BF16):
        rr_logits = rr_mdl(**rr_inputs, return_dict=True).logits.view(-1).float().cpu().numpy()
    rr_ranked = [stage1_idxs[i] for i in np.argsort(-rr_logits)]
    final_scores = {}
    for r, idx in enumerate(rr_ranked, 1):
        final_scores[idx] = final_scores.get(idx, 0.0) + 1 / (STAGE2_RRF_K + r)
    for r, idx in enumerate(stage1_idxs, 1):
        final_scores[idx] = final_scores.get(idx, 0.0) + 1 / (STAGE2_RRF_K + r)
    top_pairs = sorted(final_scores.items(), key=lambda x: -x[1])[:top_k]
    distances = np.array([[sc for _, sc in top_pairs]], dtype=np.float32)
    results = [arr[idx] for idx, _ in top_pairs]
    return distances, results

def tokenize_inputs(seq1, seq2, tokenizer):
    return tokenizer(
        seq1,
        seq2,
        add_special_tokens=True,
        return_attention_mask=True,
        padding=True,
        pad_to_multiple_of=8,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )


def init_models(device=EMBED_DEVICE, nli_repo_id=NLI_ENSEMBLE_REPO_ID, cred_repo_id=CRED_MODEL_REPO_ID, manifest_filename=ENSEMBLE_MANIFEST_FILENAME, token=HF_TOKEN):
    """
    Loads the NLI ensemble (via ensemble_config.json on Hugging Face Hub) and Credibility model
    while preserving the 4-tuple return signature (NLI_models, NLI_tokenizers, Cred_model, Cred_tokenizer).
    """
    manifest_path = hf_hub_download(repo_id=nli_repo_id,filename=manifest_filename,token=token)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    NLI_models = []
    NLI_tokenizers = []
    for spec in manifest["models"]:
        member_repo = spec.get("repo_id", nli_repo_id)
        subfolder = spec.get("subfolder")
        mdl = _load_seq_cls(member_repo, device, INFER_DTYPE, subfolder=subfolder, token=token)
        tok_kwargs = {"token": token} if token else {}
        if subfolder:
            tok_kwargs["subfolder"] = subfolder
        tok = AutoTokenizer.from_pretrained(member_repo, **tok_kwargs)
        NLI_models.append({
            "tag": spec.get("tag", subfolder or member_repo),
            "model": mdl,
            "weight": float(spec["weight"]),
            "uses_stage_prefix": bool(spec.get("uses_stage_prefix", False)),
        })
        NLI_tokenizers.append(tok)
    Cred_model = _load_seq_cls(cred_repo_id, device, INFER_DTYPE, token=token)
    cred_tok_kwargs = {"token": token} if token else {}
    Cred_tokenizer = AutoTokenizer.from_pretrained(cred_repo_id, **cred_tok_kwargs)
    print(f"Loaded NLI ensemble ({len(NLI_models)} models from '{nli_repo_id}') and Cred model ('{cred_repo_id}') from Hugging Face Hub.")
    return NLI_models, NLI_tokenizers, Cred_model, Cred_tokenizer

def classify_relationship(claim, evidence, device, model, tokenizer, stage=None):
    """Classify relationship via weighted soft-voting across the NLI ensemble."""
    nli_id2label = {0: "support", 1: "contradict", 2: "nei"}
    raw_claim = claim.strip()
    stage_claim = (f"[{str(stage).strip()}] {raw_claim}"if (stage is not None and str(stage).strip() and str(stage).lower() != "nan")else raw_claim)
    if isinstance(model, list):
        blended_probs = torch.zeros(3, dtype=torch.float32)
        with torch.inference_mode():
            for entry, tok in zip(model, tokenizer):
                c_in = stage_claim if entry["uses_stage_prefix"] else raw_claim
                inputs = tokenize_inputs(c_in, evidence.strip(), tok)
                input_ids = inputs["input_ids"].to(device, non_blocking=True)
                attention_mask = inputs["attention_mask"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=INFER_DTYPE, enabled=USE_BF16):
                    logits = entry["model"](input_ids, attention_mask=attention_mask).logits
                probs = F.softmax(logits.float(), dim=-1).squeeze(0).cpu()
                blended_probs += entry["weight"] * probs
        predicted_class_id = int(torch.argmax(blended_probs).item())
        return nli_id2label.get(predicted_class_id, f"Unknown ({predicted_class_id})")
    inputs = tokenize_inputs(raw_claim, evidence.strip(), tokenizer)
    input_ids = inputs["input_ids"].to(device, non_blocking=True)
    attention_mask = inputs["attention_mask"].to(device, non_blocking=True)
    model.eval()
    with torch.inference_mode():
        outputs = model(input_ids, attention_mask=attention_mask)
        predicted_class_id = torch.argmax(outputs.logits, dim=1).item()
    return nli_id2label.get(predicted_class_id, f"Unknown ({predicted_class_id})")

def classify_relationships_batch(claim, evidences, device, model, tokenizer, stage=None):
    """Batched weighted soft-voting across all k retrieved evidences for a single claim."""
    if not evidences:
        return []
    nli_id2label = {0: "support", 1: "contradict", 2: "nei"}
    raw_claim = claim.strip()
    stage_claim = (f"[{str(stage).strip()}] {raw_claim}"if (stage is not None and str(stage).strip() and str(stage).lower() != "nan")else raw_claim)
    clean_evs = [e.strip() for e in evidences]
    n = len(clean_evs)
    if isinstance(model, list):
        blended_probs = torch.zeros((n, 3), dtype=torch.float32)
        with torch.inference_mode():
            for entry, tok in zip(model, tokenizer):
                c_in = stage_claim if entry["uses_stage_prefix"] else raw_claim
                inputs = tokenize_inputs([c_in] * n, clean_evs, tok)
                input_ids = inputs["input_ids"].to(device, non_blocking=True)
                attention_mask = inputs["attention_mask"].to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=INFER_DTYPE, enabled=USE_BF16):
                    logits = entry["model"](input_ids, attention_mask=attention_mask).logits
                probs = F.softmax(logits.float(), dim=-1).cpu()
                blended_probs += entry["weight"] * probs
        pred_ids = torch.argmax(blended_probs, dim=1).tolist()
        return [nli_id2label.get(pid, f"Unknown ({pid})") for pid in pred_ids]
    inputs = tokenize_inputs([raw_claim] * n, clean_evs, tokenizer)
    input_ids = inputs["input_ids"].to(device, non_blocking=True)
    attention_mask = inputs["attention_mask"].to(device, non_blocking=True)
    model.eval()
    with torch.inference_mode():
        outputs = model(input_ids, attention_mask=attention_mask)
        pred_ids = torch.argmax(outputs.logits, dim=1).tolist()
    return [nli_id2label.get(pid, f"Unknown ({pid})") for pid in pred_ids]


def classify_credibility(claim, evidences, device, model, tokenizer):
    """Classify credibility of target claim given supporting and contradicting evidence."""
    inputs = tokenize_inputs(claim.strip(), evidences.strip(), tokenizer)
    input_ids = inputs["input_ids"].to(device, non_blocking=True)
    attention_mask = inputs["attention_mask"].to(device, non_blocking=True)
    model.eval()
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=INFER_DTYPE, enabled=USE_BF16):
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        predicted_class_id = torch.argmax(logits, dim=1).item()
    cred_id2label = {0: "NON_CREDIBLE", 1: "CREDIBLE"}
    return cred_id2label.get(predicted_class_id, f"Unknown ({predicted_class_id})")

def arrange_df_to_arr(df):
    arr = []
    for _, row in df.iterrows():
        arr.append({
            "text": {"Q": row["question"], "A": row["answer"]},
            "witness_id": row["witness_id"],
            "stage": row["stage"],
        })
    return arr

def get_index_and_arr_from_faiss(witness_id, df_xl, cache_dir=FAISS_CACHE_DIR):
    base_name = f"witness_{witness_id}"
    index_file = os.path.join(cache_dir, f"{base_name}.faiss")
    data_file = os.path.join(cache_dir, "faiss_data", f"{base_name}_data.json")
    df_witness = df_xl[df_xl["witness_id"] == witness_id]
    if not (os.path.exists(index_file) and os.path.exists(data_file)):
        arr = arrange_df_to_arr(df_witness)
    else:
        arr = []
    index, arr = get_or_create_knowledge_base(arr, index_file, data_file)
    return index, arr

def build_evidence_text(supporting, contradicting):
    """Builds the evidences string in the exact format expected by the Credibility model."""
    supporting_statements = "Supporting evidence:\n"
    for e in supporting:
        supporting_statements += e.strip() + "\n"
    contradict_statements = "Contradicting evidence:\n"
    for e in contradicting:
        contradict_statements += e.strip() + "\n"
    return supporting_statements + contradict_statements

def count_pair_tokens(claim, evidences, tokenizer):
    """Exact token length the Credibility model sees: <s> claim </s></s> evidences </s>."""
    enc = tokenizer(
        claim.strip(),
        evidences.strip(),
        add_special_tokens=True,
        truncation=False,
        verbose=False,
    )
    return len(enc["input_ids"])

def fit_evidences_to_limit(claim, supporting, contradicting, tokenizer, max_length=MAX_LEN):
    """
    Returns (evidences_text, n_evidence_kept, n_supporting_dropped, n_contradicting_dropped).
    `supporting` / `contradicting` must be in retrieval order (most similar first).
    """
    supporting, contradicting = list(supporting), list(contradicting)
    dropped_sup = dropped_con = 0
    while supporting and count_pair_tokens(claim, build_evidence_text(supporting, contradicting), tokenizer) > max_length:
        supporting.pop()
        dropped_sup += 1
    while contradicting and count_pair_tokens(claim, build_evidence_text(supporting, contradicting), tokenizer) > max_length:
        contradicting.pop()
        dropped_con += 1
    evidences = build_evidence_text(supporting, contradicting)
    return evidences, len(supporting) + len(contradicting), dropped_sup, dropped_con


def assess_statement(query, NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer, index, arr, k=18, stage=None, explain=False, device=EMBED_DEVICE):
    """
    Runs inference on a single unlabeled Q&A statement:
      1. Hybrid retrieval + reranker -> top-k candidate turns from the same witness
      2. NLI ensemble -> support / contradict / nei per candidate
      3. Credibility classifier -> CREDIBLE / NON_CREDIBLE / None (abstain when no support/contradict)
    Returns (credibility, evidence_list, dropped).
    """
    global LAST_SHAP_EXPLANATION
    LAST_SHAP_EXPLANATION = None
    search_query = query
    _, results = search_knowledge_base(index, search_query, arr, k)
    dropped = {"sup": 0, "con": 0}
    if not results:
        return None, [], dropped
    df = pd.DataFrame(results)
    temp = pd.DataFrame()
    temp["evidence"] = df["text"].apply(lambda x: (f'Question: {str(x.get("Q") or "")} Answer: {str(x.get("A") or "")}').strip()if isinstance(x, dict)else None)
    df = pd.concat([temp, df], axis=1, join="outer")
    df = df.drop(columns=["text"], inplace=False)
    df["claim"] = search_query
    df = df[df["claim"] != df["evidence"]]
    if df.empty:
        return None, [], dropped
    # Step 1: NLI ensemble classification
    df["Relationship"] = classify_relationships_batch(search_query, df["evidence"].tolist(), device, NLI_model, NLI_tokenizer, stage=stage)
    evidence_list = [{"evidence": row["evidence"], "relationship": row["Relationship"]}for _, row in df.iterrows()]
    # Step 2: Gather supporting and contradicting turns for Credibility classification
    supporting, contradicting = [], []
    for _, row in df.iterrows():
        if row["Relationship"] == "support":
            supporting.append(row["evidence"].strip())
        elif row["Relationship"] == "contradict":
            contradicting.append(row["evidence"].strip())
    evidences, num_of_evidence, dropped_sup, dropped_con = fit_evidences_to_limit(search_query, supporting, contradicting, Cred_tokenizer, MAX_LEN)
    if dropped_sup or dropped_con:
    dropped = {"sup": dropped_sup, "con": dropped_con}
    if explain:
        LAST_SHAP_EXPLANATION = se.shap_explain_statement(search_query,df["evidence"].tolist(),supporting[: len(supporting) - dropped_sup],contradicting[: len(contradicting) - dropped_con],NLI_model,NLI_tokenizer,Cred_model,Cred_tokenizer,stage=stage)
    if num_of_evidence > 0:
        credibility = classify_credibility(search_query, evidences, device, Cred_model, Cred_tokenizer)
    else:
        return None, evidence_list, dropped
    return credibility, evidence_list, dropped


def assess_document(df_unlabeled, output_excel_path, NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer, k=18, cache_dir=FAISS_CACHE_DIR, device=EMBED_DEVICE, explain=False):
    """
    Runs end-to-end Credibility + NLI inference on an unknown, unlabeled witness DataFrame
    (columns required: witness_id, stage, question, answer) and writes the 'assessment' Excel sheet.
    """

    required_cols = {"witness_id", "stage", "question", "answer"}
    missing = required_cols - set(df_unlabeled.columns)
    if missing:
        raise ValueError(f"Unlabeled input DataFrame is missing required columns: {sorted(missing)}")
    # Strip any accidental label columns so the pipeline treats the document strictly as unlabeled
    forbidden_gold_cols = {
        "credibility",
        "supporting_evidence",
        "contradicting_evidence",
        "not_enough_info",
        "nei_evidence",
    }
    clean_cols = [c for c in df_unlabeled.columns if c not in forbidden_gold_cols]
    df_work = df_unlabeled[clean_cols].copy().reset_index(drop=True)
    # Cache FAISS indexes per witness_id in the document
    kb_by_witness = {}
    for wid in df_work["witness_id"].dropna().unique():
        kb_by_witness[wid] = get_index_and_arr_from_faiss(wid, df_work, cache_dir=cache_dir)
    cred_predictions = []
    nli_results = []
    dropped_sup_list = []
    dropped_con_list = []
    shap_summaries = []
    shap_raw_json = []
    pbar = tqdm(df_work.iterrows(), total=len(df_work), desc="Assessing witness statements" + (" (+SHAP)" if explain else ""), unit="turn", dynamic_ncols=True)
    for _, row in pbar:
        wid = row["witness_id"]
        stage = row["stage"]
        claim_str = f"Question: {str(row['question']).strip()} Answer: {str(row['answer']).strip()}"
        index, arr = kb_by_witness[wid]
        cred_pred, ev_list, dropped = assess_statement(query=claim_str, NLI_model=NLI_model, NLI_tokenizer=NLI_tokenizer, Cred_model=Cred_model, Cred_tokenizer=Cred_tokenizer, index=index, arr=arr, k=k, stage=stage, explain=explain, device=device)
        cred_predictions.append(cred_pred if cred_pred is not None else "ABSTAIN")
        label = cred_pred if cred_pred is not None else "ABSTAIN"
        nli_results.append(json.dumps(ev_list, ensure_ascii=False))
        dropped_sup_list.append(dropped["sup"])
        dropped_con_list.append(dropped["con"])
        if explain:
            shap_summaries.append(_summarize_shap_drivers(LAST_SHAP_EXPLANATION))
            shap_raw_json.append(json.dumps(LAST_SHAP_EXPLANATION, ensure_ascii=False))
        pbar.set_postfix(witness=wid, last_pred=label)
    df_assess = df_work.copy()
    df_assess["cred_prediction"] = cred_predictions
    df_assess["NLI"] = nli_results
    df_assess["dropped_sup"] = dropped_sup_list
    df_assess["dropped_con"] = dropped_con_list
    if explain:
        df_assess["SHAP_summary"] = shap_summaries
        df_assess["SHAP_explanation"] = shap_raw_json
    if os.path.dirname(output_excel_path):
        os.makedirs(os.path.dirname(output_excel_path), exist_ok=True)
    with pd.ExcelWriter(output_excel_path, engine="openpyxl") as writer:
        df_assess.to_excel(writer, sheet_name="assessment", index=False)
    return df_assess