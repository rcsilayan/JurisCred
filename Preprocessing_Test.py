import re
from docx import Document
import pandas as pd

"""
TODO Fix finding these keywords and make them more robust and accurate. For example, "objection" should be found even if it is part of a longer word like "objectionable". as well as it actually work
"""
procedural_keywords = ["ruling", "rulings", "objection", "objections", "sustained", "overruled"]


def extract_text_from_docx(doc_path):
	"""
	Extracts text from a .docx file and returns it as a single string.
	"""
	doc = Document(doc_path)
	return "\n".join([paragraph.text for paragraph in doc.paragraphs])

def strip_non_testimonial_sections(text: str) -> str:
    start_pattern = r"P\s*R\s*O\s*C\s*E\s*E\s*D\s*I\s*N\s*G\s*S"
    end_pattern = r"O\s*R\s*D\s*E\s*R"
    relevant_text = text
    start_match = re.search(start_pattern, relevant_text, re.IGNORECASE)
    if start_match:
        relevant_text = relevant_text[start_match.end():]
    end_match = re.search(end_pattern, relevant_text, re.IGNORECASE)
    if end_match:
        relevant_text = relevant_text[:end_match.start()]

    return relevant_text.strip()

def split_relevant_text(text):
	"""
	Splits stripped text into an array of dictionaries, each containing the text, subject, and whether it's procedural or not.
	"""
	relevant_text = strip_non_testimonial_sections(text)
	arr = []

	in_proceeding = False
	proceeding_text = []
	current_proceeding = None

	current_subj = None
	q_speaker = None

	for line in relevant_text.split('\n'):
		entry = {}
		line_s = line.strip()
		if not line_s:
			continue 
		# Check for proceeding markers
		if re.match(r'^=[\s=]+$', line_s):
			if in_proceeding:
				in_proceeding = False
				current_proceeding = " ".join(proceeding_text).strip()
				proceeding_text = [] # Reset for the next block
			else:
				in_proceeding = True
			continue
		# If we're in a proceeding block, get the text and continue to the next line
		if in_proceeding:
			proceeding_text.append(line_s)
			continue


		# Check for Q. or A.
		qna_match = re.match(r'^(Q|A)\.\s*(.*)', line_s)
		if qna_match:
			print(f"Current subject: {current_subj}, Q speaker: {q_speaker}, Line: {line_s}")
			qna_type = qna_match.group(1)
			text_val = qna_match.group(2).strip()


			# Assume A == WITNESS since they are all witness testimony
			speaker = "WITNESS" if qna_type == 'A' else q_speaker

			if not speaker:
				speaker = current_subj
			entry = {
				"text": text_val,
				"subj": speaker,
			}
			if current_proceeding:
				entry["proceeding"] = current_proceeding
				
			entry["QnA"] = qna_type
			
			arr.append(entry)
			continue

		subj_match = re.match(r'^([^a-z:\n]+):(.*)', line_s)
		if subj_match:
			new_subj = subj_match.group(1).strip()
			current_subj = new_subj
			text_val = subj_match.group(2).strip()
			if current_subj and current_subj != "WITNESS":
				q_speaker = current_subj 
				
			entry = {
				"text": text_val,
				"subj": current_subj,
			}
			if current_proceeding:
				entry["proceeding"] = current_proceeding

			arr.append(entry)
			continue
		if arr:
			if arr[-1]["text"]:
				arr[-1]["text"] += " " + line_s 
			else:
				arr[-1]["text"] = line_s
	for item in arr:
		if not item["text"] or item["text"] == "":
			arr.remove(item)
			continue
		item.update({"IsProcedural": True if any(keyword in item["text"].lower() for keyword in procedural_keywords) else False})
	return arr

if __name__ == "__main__":
	doc_path = "Docs/NOVEMBER-28-2019-TESTIMONY-OF-ROEL-SAMONTE.docx"
	text = extract_text_from_docx(doc_path)
	arr = split_relevant_text(text)
	print(f"Total entries: {len(arr)}")
	for item in arr:
		print(item)
	df = pd.DataFrame(arr)
	df.to_csv("output.csv", index=False)
