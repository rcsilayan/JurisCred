# SHAP explanations for JurisCred

Explains why the two JurisCred models gave their answer on a claim and its retrieved evidence. It is
standalone: it does not import or change `JurisCred_architecture.py`.

| File | What it is |
|---|---|
| `shap_explain.py` | The module. `shap_explain(claim, evidence_items)` returns the explanation as a JSON-ready dict. |
| `run_shap_on_output.py` | Runs it on rows of the pipeline's output spreadsheet and writes a JSON file. |
| `test_shap_explain.py` | Checks the maths (see "Checks" below). |

## Setup

```
python3 -m venv venv && source venv/bin/activate
pip install torch transformers shap numpy pandas openpyxl python-dotenv
```

Tested with torch 2.14.1, transformers 5.20.2 and shap 0.54.1 (the pinned `shap==0.51.0` in
`requirements.txt` was not tested).

### Models (important)

The explanations describe whatever weights are in these folders, so they must be the runs that
produced the output being explained:

| Folder | Drive run |
|---|---|
| `models/NLI_Model` | `NLI_Model/Model/_colab_34_cd0.20_wd0.05_hd0.15_acc0.71_mf0.69` (the one ending `acc0.71`; another `_colab_34` ends `acc0.39`) |
| `models/Credibility_Model` | `Cred_Model/Model/_fullaggro_colab_Cred_30_cd0.30_wd0.05_hd0.30_acc0.81_mf0.63` |

Each folder needs `config.json`, `model.safetensors` and the tokenizer files. To use other folders, set
`NLI_MODEL_PATH` and `CRED_MODEL_PATH` (environment or `.env`). With the runs above, the models
reproduced the saved NLI labels and credibility verdicts in `pipeline_assessment.xlsx` on every row
checked (1,000 evidence items and 200 rows).

## Use

```python
import shap_explain as se
models = se.load_models("cpu")          # load once, reuse
out = se.shap_explain(
    "Question: ... Answer: ...",        # the claim
    ["Question: ... Answer: ...", ...], # retrieved evidence, same format
    models=models,
)
```

Options: `unit` (`"sentence"`, the default, or `"word"`: the pieces the NLI, credibility-text and claim
explanations are scored in), `explain_class` (default: the predicted class; or a label name/index),
`token_level_credibility` (default True: also explain the combined credibility evidence text),
`claim_level_credibility` (default False), `max_evals` (SHAP budget for word level, or for more than
10 sentences; default 500).

From a spreadsheet:

```
python run_shap_on_output.py --n 6                 # 6 random rows of the pipeline output
python run_shap_on_output.py --only-wrong --n 10   # rows the pipeline got wrong
python run_shap_on_output.py --n 3 --unit word     # score words instead of sentences
python run_shap_on_output.py --help
```

The script reads the pipeline output from the first file that exists of `assessment.xlsx` (where
`JurisCred_architecture.py` writes it) and `excel/pipeline_assessment.xlsx`; `--input <file>` picks
another one. It prints which file it read.

## Output

```
{
  "claim": str,
  "nli": [   # one per evidence item: which sentences (or words) of it drove the NLI label
    {"evidence": str, "relationship": "support|contradict|nei", "predicted_label": ...,
     "probabilities": {"support": p, "contradict": p, "nei": p},
     "explained_label": ..., "unit": "sentence|word",
     "base_value": float,   # model output with the whole evidence text masked
     "output_value": float, "additivity_gap": float,
     "segments": [{"text": str, "shap": float}, ...]}   # sentences, or words with unit="word"
  ],
  "credibility_evidence_level": {   # which evidence statements drove the verdict (the main one)
     "predicted_label": "CREDIBLE|NON_CREDIBLE", "probabilities": {...}, "explained_label": ...,
     "base_value": float,   # model output with no evidence at all
     "output_value": float,
     "items": [{"evidence": str, "relationship": "support|contradict", "shap": float}, ...]
  },
  "credibility": {...} | null,               # same shape as an nli item, on the combined evidence text
  "credibility_claim_tokens": {...} | null,  # same shape, on the claim (if enabled)
  "abstained": bool    # true when no evidence was labelled support/contradict (no credibility result)
}
```

Reading a score: `base_value + sum(shap) = output_value`, the model's probability of
`explained_label`. A positive `shap` pushes toward that label, a negative one away from it.

## Things to know

- **Sentences by default.** Text is split after `.`, `?` and `!`, at line breaks, and before
  `Answer:`, so the question and the answer of a Q&A are scored separately. Abbreviations such as
  `Mr.`, `Atty.` and `No. 13` do not end a sentence. Each sentence is one SHAP feature and masking
  removes it, so the text is rebuilt exactly and, for up to 10 sentences, the scores are exact Shapley
  values (computed over every combination, no sampling).
- **Evidence matters, claim words barely do.** On sample rows the evidence moved the credibility
  probability by up to about 0.3, while single claim words moved it by under 0.02. That is why the
  per-statement explanation is the main one and the claim explanation is off by default.
- **Abstain rule** matches the pipeline: the credibility model runs only if at least one item is
  labelled support or contradict.
- **With `unit="word"`, words are whitespace-delimited** (`"March."`, `"Question:"`), not model
  sub-word pieces. SHAP's default tokenizer-based masker rebuilt the peso sign as three peso signs, so
  it explained a slightly different text than the model saw; splitting on whitespace avoids that.
- **Inputs are stripped** before they reach the model, like `classify_relationship` and
  `classify_credibility` do. A trailing newline alone can flip a near 50/50 verdict.
- **Whitespace (word level only):** for the credibility evidence text (which has newlines) SHAP's
  word masker rebuilds newlines as spaces, so word-level results add up exactly only against that
  collapsed text; `additivity_gap` reports the difference to the original (about 0.01 or less).
  Sentence-level and evidence-level results have no such gap.
- **Near ties:** the verdict can differ from the pipeline's when the model is within about 0.01 of
  50/50, because padding to 512 (pipeline) and padding to the batch (here) give float-level
  differences.
- **Speed:** about 3 seconds per row on CPU at sentence level, about 25 seconds per row at word level
  (the default `max_evals`). Running it over every row of a large spreadsheet still takes a while.
- Most retrieved items are labelled `support` (about 79% in `pipeline_assessment.xlsx`), so many rows
  look alike.

## Checks

`python test_shap_explain.py` verifies, on small examples: sentence splitting (abbreviations,
exact rebuild); SHAP scores add up to the model output; sentence-level and evidence-level scores
equal brute-force Shapley values; labels match the pipeline's own tokenisation and argmax; the peso
sign survives word level; the output is JSON-serialisable; the abstain path works.
