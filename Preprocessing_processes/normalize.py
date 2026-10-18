import pandas as pd
import ast

def normalize_evidences(df):
    """
    Normalizes the 'evidence' column into separate columns for easier access.
    """
    try:
        evidence = df["evidence"].apply(lambda x: ast.literal_eval(f'{x}') if isinstance(x, str) else x)
        df_normalized_evidences = pd.json_normalize(evidence)
        return df_normalized_evidences
    except Exception as e:
        print(f"Error normalizing 'evidences': {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    df = pd.read_excel("IgnoreByGit/synthetic_generation/synthetic_and_real_updated_exploded.xlsx")
    df_normalized = normalize_evidences(df)
    df_normalized = pd.concat([df.drop(columns=["evidence"]), df_normalized], axis=1)
    print(f"Count of rows in the normalized DataFrame: {len(df_normalized)}")
    print(df_normalized.head())
    df_normalized.to_excel("IgnoreByGit/synthetic_generation/synthetic_and_real_updated_exploded_normalized_evidences.xlsx", index=False)