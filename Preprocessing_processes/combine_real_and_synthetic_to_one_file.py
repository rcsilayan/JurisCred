import pandas as pd

paths = [
    "IgnoreByGit/xlxs/first_extracted_question_answer.xlsx",
    "IgnoreByGit/xlxs/second_extracted_question_answer.xlsx",
    "IgnoreByGit/synthetic_generation/combined_synthetic_tsn_annotations.xlsx",
]
df = pd.DataFrame()  # Initialize an empty DataFrame
for path in paths:
    temp = pd.read_excel(path)
    df = pd.concat([df, temp], ignore_index=True)

df.to_excel("all_data_unexploded.xlsx", index=False)
