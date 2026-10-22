import pandas as pd
from sklearn.metrics import (
    precision_recall_fscore_support, accuracy_score, confusion_matrix
)

NLI_LABELS = ["support", "contradict", "nei"]
CRED_LABELS = ["CREDIBLE", "NON_CREDIBLE"]
ABSTAIN_AS_WRONG = True  # False = drop abstained rows from credibility metrics

NLI_ALIASES = {"support": "support", "supporting": "support",
               "contradict": "contradict", "contradicting": "contradict",
               "nei": "nei", "not_enough_info": "nei"}


def norm_cred(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x).strip().upper().replace("-", "_").replace(" ", "_")
    if s in ("CREDIBLE", "1"):
        return "CREDIBLE"
    if s in ("NON_CREDIBLE", "NOT_CREDIBLE", "NONCREDIBLE", "0"):
        return "NON_CREDIBLE"
    return s


def norm_nli(x):
    return NLI_ALIASES.get(str(x).strip().lower())


def stage_metrics(y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    per_class = {
        l: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
        for i, l in enumerate(labels)
    }
    return {
        "per_class": per_class,
        "macro_f1": float(f.mean()),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels),
        "n": len(y_true),
    }


def evaluate_pipeline(nli_true, nli_pred, cred_true, cred_pred):
    # NLI
    nli = stage_metrics(nli_true, nli_pred, NLI_LABELS)

    # Credibility
    pairs = list(zip(cred_true, cred_pred))
    n_abstain = sum(1 for _, p in pairs if p is None)
    if ABSTAIN_AS_WRONG:
        pairs = [(t, p if p is not None else "ABSTAIN") for t, p in pairs]
    else:
        pairs = [(t, p) for t, p in pairs if p is not None]
    ct, cp = (list(z) for z in zip(*pairs)) if pairs else ([], [])
    cred = stage_metrics(ct, cp, CRED_LABELS)

    all_f1 = [v["f1"] for v in nli["per_class"].values()] + \
             [v["f1"] for v in cred["per_class"].values()]
    overall_macro_f1 = sum(all_f1) / len(all_f1)

    return {"nli": nli, "cred": cred, "overall_macro_f1": overall_macro_f1,
            "cred_abstained": n_abstain}


def report(res, out_xlsx="metrics_report.xlsx"):
    rows = []
    for stage in ("nli", "cred"):
        for label, m in res[stage]["per_class"].items():
            rows.append({"stage": stage, "category": label, **m})
    df = pd.DataFrame(rows)
    summary = pd.DataFrame([
        {"metric": "NLI macro F1", "value": res["nli"]["macro_f1"]},
        {"metric": "NLI accuracy", "value": res["nli"]["accuracy"]},
        {"metric": "Cred macro F1", "value": res["cred"]["macro_f1"]},
        {"metric": "Cred accuracy", "value": res["cred"]["accuracy"]},
        {"metric": "Overall macro F1 (5 categories)", "value": res["overall_macro_f1"]},
        {"metric": "Cred abstentions", "value": res["cred_abstained"]},
    ])
    print(df.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))
    print("NLI confusion (rows=true, cols=pred):", NLI_LABELS)
    print(res["nli"]["confusion"])
    print("Cred confusion:", CRED_LABELS)
    print(res["cred"]["confusion"])
    with pd.ExcelWriter(out_xlsx) as w:
        df.to_excel(w, sheet_name="per_class", index=False)
        summary.to_excel(w, sheet_name="summary", index=False)


if __name__ == "__main__":
    # Self-test with hand-checkable numbers
    nt = ["support", "support", "contradict", "nei"]
    npred = ["support", "contradict", "contradict", "nei"]
    ct = ["CREDIBLE", "CREDIBLE", "NON_CREDIBLE", "NON_CREDIBLE"]
    cpred = ["CREDIBLE", "NON_CREDIBLE", "NON_CREDIBLE", None]
    res = evaluate_pipeline(nt, npred, ct, cpred)
    report(res, "metrics_selftest.xlsx")