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
    texts = [entry.get("text", "") for entry in arr]
    vectors = encode_texts(texts)
    vector_dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(vector_dimension)
    index.add(vectors)
    faiss.write_index(index, index_path)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)

    print(f"Index saved to {index_path} and data saved to {data_path}")
    return index, arr

def search_knowledge_base(index, query, arr, top_k=5):
    query_vector = encode_texts([query])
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
    doc_path = "<insert doc path here>"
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

    search_query = "That was not my signature po sir"
    distances, results = search_knowledge_base(index, search_query, arr)
    print("Distances:", distances)
    print("Results:", results)