import ast
import pandas as pd

evidence_cols = {
    "supporting_evidence": "support",
    "contradicting_evidence": "contradict",
    "not_enough_info": "not_enough_info"
}

def explode_evidences(df):
    rows = []
    for _, row in df.iterrows():

        # Keep all columns except the original evidence columns
        base = row.drop(labels=list(evidence_cols.keys())).to_dict()

        for evidence_col, evidence_type in evidence_cols.items():

            value = row[evidence_col]

            if pd.isna(value) or value is None:
                continue

            try:
                # Your cell:
                # {'Q': 'Question 1', 'A': 'Answer 1'}, {'Q': 'Question 2', 'A': 'Answer 2'}
                #
                # becomes:
                # [
                #     {'Q': 'Question 1', 'A': 'Answer 1'},
                #     {'Q': 'Question 2', 'A': 'Answer 2'}
                # ]
                evidence_list = ast.literal_eval(f"[{value}]")

            except (ValueError, SyntaxError) as e:
                print(f"Could not parse row {_}, column {evidence_col}: {e}")
                continue

            for evidence in evidence_list:
                new_row = base.copy()
                new_row["evidence"] = evidence
                new_row["evidence_type"] = evidence_type

                rows.append(new_row)
    return rows

if __name__ == "__main__":
    df = pd.read_excel("second_extracted_question_answer.xlsx")  # Load your DataFrame from Excel
    df_exploded = pd.DataFrame(explode_evidences(df))
    df_exploded.to_excel("second_extracted_question_answer_exploded.xlsx", index=False)