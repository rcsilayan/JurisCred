import Preprocessing_Test
import pandas as pd
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch.nn.functional as F
from huggingface_hub import HfApi
from pathlib import Path
import faiss
import json
from sentence_transformers import SentenceTransformer
import os

"""
Set the Hugging Face Hub to offline mode.
Set as comment during initial run to allow model download, then uncomment for offline use.
"""
os.environ["HF_HUB_OFFLINE"] = "1"

MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
EMBED_MODEL = SentenceTransformer(MODEL_NAME, device='cpu')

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
    return Preprocessing_Test.extract_text_from_docx(doc_path)

def split_relevant_text(text):
    """
    Splits the text into relevant sections for further processing.
    """
    return Preprocessing_Test.split_relevant_text(text)

def prepare_text_for_classification(text):
    """
    Prepares text for classification by performing any necessary preprocessing steps.
    """
    # TODO implement the preprocessing logic, such as tokenization, lowercasing, removing special characters, etc.
    pass

def classify_relationship():
    """
    classify relationship of target text and retrieved text
    """
    # TODO implement the classification logic
    pass

def classify_credibility():
    """
    classify credibility of target text and retrieved text
    """
    # TODO implement the classification logic
    pass

def shap_explain():
    """
    explain the classification result using SHAP
    """
    # TODO implement the SHAP explanation logic
    pass

if __name__ == "__main__":
    doc_path = "<insert docs path>"
    base_name = Path(doc_path).stem
    index_file = f"faiss_index/{base_name}.faiss"
    data_file = f"faiss_index/faiss_data/{base_name}_data.json"

    # Only parse document if index files don't already exist
    if not (os.path.exists(index_file) and os.path.exists(data_file)):
        text = Preprocessing_Test.extract_text_from_docx(doc_path)
        arr = Preprocessing_Test.split_relevant_text(text)
    else:
        arr = []

    index, arr = get_or_create_knowledge_base(arr, index_file, data_file)

    search_query = "insert search query"
    distances, results = search_knowledge_base(index, search_query, arr)
    print("Distances:", distances)
    print("Results:", results)