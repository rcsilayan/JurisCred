import pandas as pd
import json
import ast


def explode_evidences(df):
    """
    Explodes the evidence columns so each evidence item becomes a separate row.
    Supports actual Python lists and strings containing JSON/Python lists.
    """

    evidence_cols = {
        "supporting_evidence": "support",
        "contradicting_evidence": "contradict",
        "not_enough_info": "nei"
    }
    frames = []
    for col, label in evidence_cols.items():
        temp = df.drop(columns=list(evidence_cols.keys())).copy()
        def parse_evidence(value):
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    try:
                        value = ast.literal_eval(value)
                    except (ValueError, SyntaxError):
                        return [value] if value.strip() else []

            if isinstance(value, list):
                return value

            if value is None or (isinstance(value, float) and pd.isna(value)):
                return []

            return [value]
        temp["evidence"] = df[col].apply(parse_evidence)
        temp["evidence_type"] = label
        temp = temp.explode("evidence", ignore_index=True)
        temp = temp.dropna(subset=["evidence"])
        temp = temp[
            ~temp["evidence"].apply(
                lambda x: isinstance(x, str) and x.strip() in ("", "[]")
            )
        ]

        frames.append(temp)

    return pd.concat(frames, ignore_index=True)

if __name__ == "__main__":
    df = pd.read_excel("IgnoreByGit/Updated_Cred_moreNEI.xlsx")  # Load your DataFrame from Excel
    exploded_df = explode_evidences(df)
    print(f"Count of rows in the exploded DataFrame: {len(exploded_df)}")  # Display the count of rows in the exploded DataFrame
    print(exploded_df.dtypes)
    print(exploded_df.dtypes)

    exploded_df.to_excel("IgnoreByGit/Updated_Cred_moreNEI_exploded.xlsx", index=False)
    print(exploded_df.head())
# 