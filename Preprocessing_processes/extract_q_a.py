import pandas as pd
import ast

def extract_question_answer(path):
    """
    Extracts the question and answer from a string representation of a dictionary.
    Returns a tuple (question, answer).
    """
    df = pd.read_excel(path)
    print(f"Data types:\n{df.dtypes}")
    temp = df.drop(columns=["supporting_evidence","contradicting_evidence","not_enough_info", "witness_id", "stage", "credibility_label"]).copy()
    evidence_cols = df.drop(columns=["text", "witness_id", "stage", "credibility_label"]).copy()

    temp["question"] = df["text"].apply(lambda x: ast.literal_eval(x).get("Q") if pd.notnull(x) else None)
    temp["answer"] = df["text"].apply(lambda x: ast.literal_eval(x).get("A") if pd.notnull(x) else None)

    df = pd.concat([temp, df], axis=1, join="outer")
    df = df.drop(columns=["text"], inplace=False)

    return df

if __name__ == "__main__":
    path = "second_extracted_question_answer.xlsx"
    df = extract_question_answer(path)
    print(df.head())
    df.to_excel("second_extracted_question_answer.xlsx", index=False)