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
"""
Set the Hugging Face Hub to offline mode.
Set as comment during initial run to allow model download, then uncomment for offline use.
"""
load_dotenv()

os.environ["HF_HUB_OFFLINE"] = "1"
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
            print(f"Preferred device '{preference}' is not available. Falling back to automatic detection.")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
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

def extract_text_from_docx(doc_path):
    """
    Extracts text from a .docx file and returns it as a single string.
    """
    return docx_Preprocessing_Test.extract_text_from_docx(doc_path)

def split_relevant_text(text):
    """
    Splits the text into relevant sections for further processing.
    """
    return docx_Preprocessing_Test.split_relevant_text(text)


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
    NLI_model = AutoModelForSequenceClassification.from_pretrained("models/NLI_Model").to(device)
    Cred_model = AutoModelForSequenceClassification.from_pretrained("models/Credibility_Model").to(device)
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
    predicted_label = nli_id2label.get(predicted_class_id, f"Unknown ({predicted_class_id})")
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
    predicted_label = cred_id2label.get(predicted_class_id, f"Unknown ({predicted_class_id})")
    return predicted_label

def shap_explain():
    """
    explain the classification result using SHAP
    """
    # TODO implement the SHAP explanation logic
    pass

def run_program(query, relevant_texts, witness_id, NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer, k=5):
    # Get or create knowledge base from document
    if witness_id == 1:
        doc_path = "Docs/NOVEMBER-28-2019-TESTIMONY-OF-ROEL-SAMONTE.docx"
    else:
        doc_path = "Docs/TESTIMONY-OF-JESSICA-SEMANES-AUG.-15-2013.docx"
    base_name = Path(doc_path).stem
    index_file = f"faiss_index/{base_name}.faiss"
    data_file = f"faiss_index/faiss_data/{base_name}_data.json"

    if not (os.path.exists(index_file) and os.path.exists(data_file)):
        text = docx_Preprocessing_Test.extract_text_from_docx(doc_path)
        arr = docx_Preprocessing_Test.split_relevant_text(text)
    else:
        arr = []
    index, arr = get_or_create_knowledge_base(arr, index_file, data_file)

    # Find similar sentences in knowledge base
    search_query = query
    distances, results = search_knowledge_base(index, search_query, arr, k)

    # Process knowledge base query
    df = pd.DataFrame(results)
    temp = pd.DataFrame()
    temp["evidence"] = df["text"].apply(lambda x: (f'Question: {str(x.get("Q") or "")} Answer: {str(x.get("A") or "")}').strip() if isinstance(x, dict) else None)
    
    num_of_related = 0
    for _, row in temp.iterrows():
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
    
    
    df = pd.concat([temp, df], axis=1, join="outer")
    df = df.drop(columns=["text"], inplace=False)
    df["claim"] = search_query

    # Start NLI
    df["Relationship"] = df.apply(lambda row: classify_relationship(row["claim"], row["evidence"], device, NLI_model, NLI_tokenizer), axis=1)
    evidence_dict = {}
    evidence_list = []
    for _, row in df.iterrows():
        evidence_dict["evidence"] = row["evidence"]
        evidence_dict["relationship"] = row["Relationship"]
        evidence_list.append(evidence_dict)
    # Start Credibility Assessment
    supporting_statements = "Supporting evidence:\n"
    contradict_statements = "Contradicting evidence:\n"
    num_of_evidence = 0
    for _, row in df.iterrows():
        if row["Relationship"] == 'support':
            supporting_statements = supporting_statements + row["evidence"].strip() + "\n"
            num_of_evidence += 1
        elif row["Relationship"] == 'contradict':
            contradict_statements = contradict_statements + row["evidence"].strip() + "\n"
            num_of_evidence += 1
    evidences = supporting_statements + contradict_statements
    if num_of_evidence > 0:
        credibility = classify_credibility(search_query, evidences, device, Cred_model, Cred_tokenizer)
    else:
        print("No relevant evidence is passed to the credibility classifier, model will abstain from classifying")
        return None, precision_at_k, recall_at_k, evidence_list
    print(f"Claim: {search_query} | Credibility: {credibility}")
    return credibility, precision_at_k, recall_at_k, evidence_list

if __name__ == "__main__":
    df_assess = pd.read_excel('excel/assess_pipeline.xlsx')
    df_assess["supporting_evidence"] = df_assess["supporting_evidence"].apply(lambda row: ast.literal_eval(row))
    df_assess["contradicting_evidence"] = df_assess["contradicting_evidence"].apply(lambda row: ast.literal_eval(row))
    device = get_device()
    for cols in ('cred_prediction', 'p_at_k', 'r_at_k', 'NLI'):
        df_assess[cols] = None
    NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer = init_models(device)
    for idx, row in df_assess.iterrows():
        relevant_texts = []
        query = f'Question: {row["question"]} Answer: {row["answer"]}'
        if isinstance(row["supporting_evidence"], list):
            for evidence in row["supporting_evidence"]:
                if isinstance(evidence, dict):
                    q_text = evidence.get("Q", "")
                    a_text = evidence.get("A", "")
                    formatted_evidence = f'Question: {q_text} Answer: {a_text}'.strip()
                    relevant_texts.append(formatted_evidence)
        if isinstance(row["contradicting_evidence"], list):
            for evidence in row["contradicting_evidence"]:
                if isinstance(evidence, dict):
                    q_text = evidence.get("Q", "")
                    a_text = evidence.get("A", "")
                    formatted_evidence = f'Question: {q_text} Answer: {a_text}'.strip()
                    relevant_texts.append(formatted_evidence)
        pred, p_at_k, r_at_k, evidence_dict = run_program(query, relevant_texts, row["witness_id"], NLI_model, NLI_tokenizer, Cred_model, Cred_tokenizer)
        df_assess.at[idx, "cred_prediction"] = pred
        df_assess.at[idx, "p_at_k"] = p_at_k
        df_assess.at[idx, "r_at_k"] = r_at_k
        df_assess.at[idx, "NLI"] = evidence_dict
    df_assess.to_excel("assessment.xlsx", index=False)


