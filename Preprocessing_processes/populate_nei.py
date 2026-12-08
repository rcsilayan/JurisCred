import pandas as pd
import random
import ast
import explode_evidence as ee
import normalize 
random = random.Random()  

df = pd.read_excel('excel/V3 dataset/Credibility_dataset_5000_REVIEWED_V3.xlsx')
df['not_enough_info'] = df['not_enough_info'].astype(object)
prev_id = -1
for index, row in df.iterrows():
    claim = {}
    claim["Q"] = row['question']
    claim["A"] = row['answer']
    transcript_id = row['transcript_id']

    if transcript_id != prev_id:
        prev_id = transcript_id
        print(f"Processing transcript_id: {transcript_id}")

    df_transcript = df[df['transcript_id'] == transcript_id]
    added = 0

    evidences_supporting = row['supporting_evidence']
    evidences_contradicting = row['contradicting_evidence']
    evidences_not_enough_info = row['not_enough_info']
    
    evidences = []
    for evidence in [evidences_supporting, evidences_contradicting, evidences_not_enough_info]:
        evidence_list = ast.literal_eval(evidence) if isinstance(evidence, str) else []
        evidences.extend(evidence_list)
    evidences_not_enough_info = ast.literal_eval(evidences_not_enough_info) if isinstance(evidences_not_enough_info, str) else []
    while added < 1:
        random_index = random.randint(0, len(df_transcript) - 1)
        random_row = df_transcript.iloc[random_index]
        if random_row['question'] != claim["Q"]: # if a random question is not the same as the original question
            random_row_dict = {}
            random_row_dict["Q"] = random_row['question']
            random_row_dict["A"] = random_row['answer']
            if random_row_dict not in evidences and random_row_dict != claim: # if a random question is not already in the claim dictionary
                evidences.append(random_row_dict)  # Add the random question and answer to the evidences list
                evidences_not_enough_info.append(random_row_dict)  # Add the random question and answer to the not_enough_info list
                added += 1

        if added == 1:
            break

    df.at[index, 'not_enough_info'] = evidences_not_enough_info


exploded_df = ee.explode_evidences(df)

df_normalized = normalize.normalize_evidences(exploded_df)
df_normalized = pd.concat([exploded_df.drop(columns=["evidence"]), df_normalized], axis=1)
print(f"Count of rows in the normalized DataFrame: {len(df_normalized)}")
print(df_normalized.head())
df_normalized.to_excel('excel/V3 dataset/NLI_Dataset_Plus_1_NEI.xlsx', index=False)





