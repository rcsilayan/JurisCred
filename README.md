# JurisCred: Statement-Level RoBERTa Classification for Detecting Credibility Assessment Statements in Witness Testimonies of Philippine Lower Courts' Breach of Contract Cases

**Developed by Student Researchers from the Computer Science Department of Adamson University:**
* Jomari C. Flores
* John Angelus Catalan
* Aldrin B. Navarro
* Reinbert C. Silayan

---

## What is JurisCred?

**JurisCred** is a Retrieval-Augmented Classification (RAC) architecture developed to assess statement-level credibility in witness testimonies from Philippine lower-court breach of contract cases.
The pipeline combines two-stage hybrid retrieval (`BAAI/bge-m3` dense search + cleaned BM25 + `BAAI/bge-reranker-v2-m3`), a weighted Natural Language Inference (NLI) transformer ensemble (`mDeBERTa-v3`, `XLM-RoBERTa-Large`, and `BGE-M3`), a statement-level Credibility classifier (`jcblaise/roberta-tagalog-large`), and optional SHAP explainability.
---
### Ethical Scope & Data Disclaimer
* **Synthetic Training Data:** The models were trained on validated synthetic Transcripts of Stenographic Notes (TSNs) generated via LLMs based on real Philippine breach of contract cases. Any apparent bias toward specific names, places, or entities during inference is purely coincidental.
* **Decision Support Only:** JurisCred is a research prototype built to observe how transformer architectures predict statement-level consistency and credibility. It is **not** intended to automate judicial determinations—even after further research, systems of this kind should serve strictly as **decision-support tools**, never decision-makers.
---
## Important Note
* **Hardware Requirements:** This architecture loads **5 transformer deep learning classifiers** (4 NLI ensemble models + 1 Credibility classifier) alongside **2 transformer retrieval/reranking models** (`BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`), typically requiring **~8–16 GB of VRAM** (a GPU equivalent to an NVIDIA **T4** or **RTX 5060 Ti**). If your local machine cannot run multiple deep learning models simultaneously, consider adapting the code and running it on an online notebook environment such as **Google Colab**.
---
# How Does it Work?
1. **Clone or download the repository:**
   ```bash
   git clone https://github.com/rcsilayan/JurisCred
   cd JurisCred
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: GPU acceleration typically requires an NVIDIA RTX 20-series or newer GPU with drivers supporting CUDA 13.2.)*
   
5. **Configure your Hugging Face token:**
   * Obtain an access token with read permissions from [Hugging Face Settings](https://huggingface.co/settings/tokens).
   * Create a `.env` file in the root folder (same directory as `run_architecture.py`) and add:
     ```env
     HF_TOKEN=your_huggingface_token_here
     ```
---
## How to Run
1. Prepare an unlabeled witness transcript in **`.docx`** format.
2. Run the inference pipeline:
   ```bash
   python run_architecture.py
   ```
3. Follow the interactive prompts:
   * **Select `.docx` file:** Choose your transcript file.
   * **Enter Witness ID:** Provide a numeric ID for the witness. *(Note: Use a unique numeric ID per transcript, using the same id for different witnesses/transcripts will prevent from creating a new knowledge base)*
   * **Select output folder:** Choose where the results will be saved.
   * **Enable SHAP (optional):** Choose whether to generate Shapley attribution explanations (`y/n`).
4. Wait for the pipeline to complete. The results will be exported to your chosen folder as `assessment_<transcript_name>.xlsx` containing credibility predictions (`CREDIBLE`, `NON_CREDIBLE`, or `ABSTAIN`) and retrieved NLI evidence relationships.
---
## Limitations
* **Input Format:** `run_architecture.py` is built specifically for `.docx` court transcripts and may not work on `.pdf`, `.txt`, or scanned documents. Additionally, only 1 court transcript format was used as a basis for this study, if your court format differs from the one we used, the docx processing may not work
* **Generalizability:** Because the few-shot synthetic generation was modeled on a limited variety of Philippine breach of contract transcripts, model generalizability and document segmentation accuracy are not guaranteed across unseen court formatting styles or other case types.
---
## References & Foundation Models

This project builds upon the following pretrained models and research works:

* **RoBERTa-Tagalog:** Cruz, J. C. B., & Cheng, C. (2021). *Improving Large-scale Language Models and Resources for Filipino*. arXiv preprint [arXiv:2111.06053](https://arxiv.org/abs/2111.06053).
* **BGE-M3 Embedding & Reranker:** Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*. arXiv preprint [arXiv:2402.03216](https://arxiv.org/abs/2402.03216).
* **LLM-Based Dense Retrieval Foundation:** Li, C., Liu, Z., Xiao, S., & Shao, Y. (2023). *Making Large Language Models A Better Foundation For Dense Retrieval*. arXiv preprint [arXiv:2312.15503](https://arxiv.org/abs/2312.15503).
* **XLM-RoBERTa-Large-XNLI:** Davison, J. (2020). *joeddav/xlm-roberta-large-xnli* [Pretrained NLI checkpoint]. Hugging Face Hub: [https://huggingface.co/joeddav/xlm-roberta-large-xnli](https://huggingface.co/joeddav/xlm-roberta-large-xnli).
