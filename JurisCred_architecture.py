import Preprocessing_processes.docx_Preprocessing_Test as docx_Preprocessing_Test
import pandas as pd
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch.nn.functional as F
from huggingface_hub import HfApi
from pathlib import Path
import faiss
import json
import ast
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
from metrics import evaluate_pipeline, report, norm_cred, norm_nli

"""
Set the Hugging Face Hub to offline mode.
Set as comment during initial run to allow model download, then uncomment for offline use.
"""
load_dotenv()
# os.environ["HF_HUB_OFFLINE"] = "1"
MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
EMBED_MODEL = SentenceTransformer(MODEL_NAME, device='cpu')

"""
NLI_MODEL_NAME = 'RCSCode/JurisCred_NLI_model'
CRED_MODEL_NAME = 'RCSCode/JurisCred_Cred_model'
HF_KEY = os.getenv('HF_KEY')
"""


def get_device(preference="cuda"):
    if preference:
        if preference.lower() == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        elif preference.lower() == "cpu":
            return torch.device("cpu")
        else:
            print(
                f"Preferred device '{preference}' is not available. Falling back to automatic detection.")
    device = torch.device(
        "cuda") if torch.cuda.is_available() else torch.device("cpu")
    return device


def format_qa_for_embedding(entry):
    """
    Extracts and linearizes the structured Q&A dictionary into an embedding-ready string.
    """
    text_val = entry.get("text", "")
    if isinstance(text_val, dict):
        q = text_val.get("Q", "").strip()
        a = text_val.get("A", "").strip()
        return f"Question: {q} Answer: {a}"
    return str(text_val).strip()


def encode_texts(texts):
    """
    Encodes a list of texts into vector representations using CPU and returns float32 numpy arrays.
    """
    vectors = EMBED_MODEL.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def get_or_create_knowledge_base(arr, index_path="kb_index.faiss", data_path="kb_data.json"):
    """
    Loads FAISS index and JSON metadata from disk if they exist;
    otherwise creates, saves, and returns them.
    """
    if os.path.exists(index_path) and os.path.exists(data_path):
        print(f"Loading existing FAISS index from {index_path}...")
        index = faiss.read_index(index_path)
        with open(data_path, "r", encoding="utf-8") as f:
            stored_arr = json.load(f)
        return index, stored_arr

    print("Creating new FAISS index...")
    # Ensure destination directories exist
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    texts = [format_qa_for_embedding(entry) for entry in arr]
    vectors = encode_texts(texts)

    # Ensure float32 format
    if not isinstance(vectors, np.ndarray):
        vectors = np.array(vectors)
    vectors = vectors.astype(np.float32)

    # L2 normalize vectors for IndexFlatIP (Cosine Similarity)
    faiss.normalize_L2(vectors)

    vector_dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(vector_dimension)
    index.add(vectors)

    faiss.write_index(index, index_path)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)

    print(f"Index saved to {index_path} and data saved to {data_path}")
    return index, arr


def search_knowledge_base(index, query, arr, top_k=5):
    # Linearize query if it arrives as a structured dict
    if isinstance(query, dict):
        query_text = f"Question: {query.get('Q', '').strip()} Answer: {query.get('A', '').strip()}"
    else:
        query_text = str(query).strip()

    query_vector = encode_texts([query_text])
    faiss.normalize_L2(query_vector)

    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        if 0 <= idx < len(arr):
            results.append(arr[idx])
    return distances, results


def tokenize_inputs(seq1, seq2, tokenizer):
    inputs = tokenizer(
        seq1, seq2,
        add_special_tokens=True,
        return_attention_mask=True,
        padding='max_length',
        truncation=True,
        max_length=512,
        return_tensors='pt'
    )
    return inputs


def init_models(device):
    """
    Seperate model initialization to avoid retrieving the model from HF for each evidence
    """
    NLI_model = AutoModelForSequenceClassification.from_pretrained(
        "models/NLI_Model").to(device)
    Cred_model = AutoModelForSequenceClassification.from_pretrained(
        "models/Credibility_Model").to(device)
    NLI_tokenizer = AutoTokenizer.from_pretrained("models/NLI_Model")
    Cred_tokenizer = AutoTokenizer.from_pretrained("models/Credibility_Model")
    return NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer


def classify_relationship(claim, evidence, device, model, tokenizer):
    """
    classify relationship of target text and retrieved text
    """

    inputs = tokenize_inputs(claim.strip(), evidence.strip(), tokenizer)
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        predicted_class_id = torch.argmax(logits, dim=1).item()
    nli_id2label = {0: 'support', 1: 'contradict', 2: 'nei'}
    predicted_label = nli_id2label.get(
        predicted_class_id, f"Unknown ({predicted_class_id})")
    return predicted_label


def classify_credibility(claim, evidences, device, model, tokenizer):
    """
    classify credibility of target text and retrieved text
    """
    inputs = tokenize_inputs(claim.strip(), evidences.strip(), tokenizer)
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        predicted_class_id = torch.argmax(logits, dim=1).item()
    cred_id2label = {0: "NON_CREDIBLE", 1: "CREDIBLE"}
    predicted_label = cred_id2label.get(
        predicted_class_id, f"Unknown ({predicted_class_id})")
    return predicted_label


def shap_explain():
    """
    explain the classification result using SHAP
    """
    # TODO implement the SHAP explanation logic
    pass


def arrange_df_to_arr(df):
    arr = []
    for _, row in df.iterrows():
        row_value = {}
        text_dict = {}
        text_dict["Q"] = row["question"]
        text_dict["A"] = row["answer"]
        row_value["text"] = text_dict
        row_value["witness_id"] = row["witness_id"]
        row_value["stage"] = row["stage"]

        arr.append(row_value)
    return arr


def safe_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str) and x.strip():
        try:
            v = ast.literal_eval(x)
            if isinstance(v, (list, tuple)):
                return list(v)
            return [v]
        except (ValueError, SyntaxError):
            return []
    return []


def fmt_evidence(e):
    return f'Question: {e.get("Q", "")} Answer: {e.get("A", "")}'.strip()


def build_gold_map(row):
    gold = {}
    for col, label in (("supporting_evidence", "support"),
                       ("contradicting_evidence", "contradict"),
                       ("not_enough_info", "nei")):
        if col in row:
            for e in safe_list(row[col]):
                if isinstance(e, dict):
                    gold[fmt_evidence(e)] = label
    return gold


def run_program(query, relevant_texts, witness_id, NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer, df_xl, k=6):
    # Get or create knowledge base from document
    base_name = f"witness_{witness_id}"
    index_file = f"faiss_index/{base_name}.faiss"
    data_file = f"faiss_index/faiss_data/{base_name}_data.json"
    df_xl = df_xl[df_xl["witness_id"] == witness_id]
    if not (os.path.exists(index_file) and os.path.exists(data_file)):
        arr = arrange_df_to_arr(df_xl)
    else:
        arr = []
    index, arr = get_or_create_knowledge_base(arr, index_file, data_file)

    # Find similar sentences in knowledge base
    search_query = query
    distances, results = search_knowledge_base(index, search_query, arr, k)

    # Process knowledge base query
    df = pd.DataFrame(results)
    temp = pd.DataFrame()
    temp["evidence"] = df["text"].apply(lambda x: (
        f'Question: {str(x.get("Q") or "")} Answer: {str(x.get("A") or "")}').strip() if isinstance(x, dict) else None)

    df = pd.concat([temp, df], axis=1, join="outer")
    df = df.drop(columns=["text"], inplace=False)
    df["claim"] = search_query
    df = df[df["claim"] != df["evidence"]]

    num_of_related = 0
    for _, row in df.iterrows():
        if row["evidence"] in relevant_texts:
            num_of_related += 1
    precision_at_k = num_of_related / k
    print(f"{precision_at_k:.2f}")
    if len(relevant_texts) != 0:
        recall_at_k = num_of_related / len(relevant_texts)
        print(f"{recall_at_k:.2f}")
    else:
        recall_at_k = None
        print("No True relevant text")
    # Start NLI
    # Reassign the dataframe to keep only non-matching rows
    df["Relationship"] = df.apply(lambda row: classify_relationship(
        row["claim"], row["evidence"], device, NLI_model, NLI_tokenizer), axis=1)
    evidence_list = []
    for _, row in df.iterrows():
        evidence_list.append(
            {"evidence": row["evidence"], "relationship": row["Relationship"]})
    # Start Credibility Assessment
    supporting_statements = "Supporting evidence:\n"
    contradict_statements = "Contradicting evidence:\n"
    num_of_evidence = 0
    for _, row in df.iterrows():
        if row["Relationship"] == 'support':
            supporting_statements = supporting_statements + \
                row["evidence"].strip() + "\n"
            num_of_evidence += 1
        elif row["Relationship"] == 'contradict':
            contradict_statements = contradict_statements + \
                row["evidence"].strip() + "\n"
            num_of_evidence += 1
    evidences = supporting_statements + contradict_statements
    if num_of_evidence > 0:
        credibility = classify_credibility(
            search_query, evidences, device, Cred_model, Cred_tokenizer)
    else:
        print("No relevant evidence is passed to the credibility classifier, model will abstain from classifying")
        return None, precision_at_k, recall_at_k, evidence_list
    print(f"Claim: {search_query} | Credibility: {credibility}")
    return credibility, precision_at_k, recall_at_k, evidence_list


if __name__ == "__main__":
    df_assess = pd.read_excel("excel/Credibility_updated_dataset.xlsx")
    df_assess = df_assess.head(20)
    df_assess["supporting_evidence"] = df_assess["supporting_evidence"].apply(
        safe_list)
    df_assess["contradicting_evidence"] = df_assess["contradicting_evidence"].apply(
        safe_list)
    device = get_device()
    for cols in ('cred_prediction', 'p_at_k', 'r_at_k', 'NLI'):
        df_assess[cols] = None
    NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer = init_models(device)
    nli_true, nli_pred, cred_true, cred_pred = [], [], [], []
    for idx, row in df_assess.iterrows():
        relevant_texts = []
        query = f'Question: {row["question"]} Answer: {row["answer"]}'
        if isinstance(row["supporting_evidence"], list):
            for evidence in row["supporting_evidence"]:
                if isinstance(evidence, dict):
                    q_text = evidence.get("Q", "")
                    a_text = evidence.get("A", "")
                    formatted_evidence = f'Question: {q_text} Answer: {a_text}'.strip(
                    )
                    relevant_texts.append(formatted_evidence)
        if isinstance(row["contradicting_evidence"], list):
            for evidence in row["contradicting_evidence"]:
                if isinstance(evidence, dict):
                    q_text = evidence.get("Q", "")
                    a_text = evidence.get("A", "")
                    formatted_evidence = f'Question: {q_text} Answer: {a_text}'.strip(
                    )
                    relevant_texts.append(formatted_evidence)
        pred, p_at_k, r_at_k, evidence_dict = run_program(
            query, relevant_texts, row["witness_id"], NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer, df_assess)
        df_assess.at[idx, "cred_prediction"] = pred
        df_assess.at[idx, "p_at_k"] = p_at_k
        df_assess.at[idx, "r_at_k"] = r_at_k
        df_assess.at[idx, "NLI"] = evidence_dict
        gold_map = build_gold_map(row)
        for ev in evidence_dict:
            g = gold_map.get(ev["evidence"])
            if g is not None:
                nli_true.append(g)
                nli_pred.append(norm_nli(ev["relationship"]))
        cred_true.append(norm_cred(row["credibility_label"]))
        cred_pred.append(norm_cred(pred))
    for col in ("NLI", "supporting_evidence", "contradicting_evidence"):
        df_assess[col] = df_assess[col].apply(json.dumps)
    df_assess.to_excel("assessment.xlsx", index=False)
    print(len(nli_true), len(cred_true))
    report(evaluate_pipeline(nli_true, nli_pred, cred_true, cred_pred))
