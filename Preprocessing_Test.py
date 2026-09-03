import re
from docx import Document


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

def strip_non_testimonial_sections(text):
	"""
	Removes non-testimonial sections from the text, such as the start of the proceedings, and any text after the testimony ends.
	"""
	keyword = "P R O C E E D I N G S"
	keyword2 = "O R D E R"
	if keyword in text:
		relevant_text = text.split(keyword, 1)[1].strip()
	else:
		relevant_text = text.strip()
	if keyword2 in text:
		relevant_text = text.split(keyword2, 1)[0].strip()
	return relevant_text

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
		entry["IsProcedural"] = True if any(keyword in line_s.lower() for keyword in procedural_keywords) else False
		if not line_s:
			continue 
		if re.match(r'^=[\s=]+$', line_s):
			if in_proceeding:
				in_proceeding = False
				current_proceeding = " ".join(proceeding_text).strip()
				proceeding_text = [] # Reset for the next block
			else:
				in_proceeding = True
			continue

		if in_proceeding:
			proceeding_text.append(line_s)
			continue
		# Check for Q. or A.
		qna_match = re.match(r'^(Q|A)\.\s*(.*)', line_s)
		if qna_match:
			qna_type = qna_match.group(1)
			text_val = qna_match.group(2).strip()

			speaker = current_subj if qna_type == 'A' else q_speaker

			entry = {
				"text": text_val,
				"subj": speaker,
				"IsProcedural": entry["IsProcedural"]
			}
			if current_proceeding:
				entry["proceeding"] = current_proceeding
				
			entry["QnA"] = qna_type
			
			arr.append(entry)
			continue

		subj_match = re.match(r'^([^a-z:\n]+):(.*)', line_s)
		if subj_match:
			new_subj = subj_match.group(1).strip()
			text_val = subj_match.group(2).strip()

			if current_subj and current_subj != new_subj:
				q_speaker = current_subj 
				
			current_subj = new_subj

			entry = {
				"text": text_val,
				"subj": current_subj,
				"IsProcedural": entry["IsProcedural"]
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
	return arr

if __name__ == "__main__":
	doc_path = "<insert doc path here>"
	text = extract_text_from_docx(doc_path)
	arr = split_relevant_text(text)
	print(f"Total entries: {len(arr)}")
	for item in arr:
		print(item)
