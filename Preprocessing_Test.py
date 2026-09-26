import re
from docx import Document
import pandas as pd

procedural_keywords = ["ruling", "rulings", "objection", "objections", "sustained", "overruled"]

def normalize_quotes_and_symbols(text: str) -> str:
    """
    Replaces smart/curly quotes, apostrophes, and unusual dashes with standard ASCII equivalents.
    """
    replacements = {
        '“': '"',
        '”': '"',
        '‘': "'",
        '’': "'",
        '`': "'",
        '–': '-',
        '—': '-'
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

def extract_text_from_docx(doc_path):
    """
    Extracts text from a .docx file and returns it as a single string.
    """
    doc = Document(doc_path)
    raw_text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return normalize_quotes_and_symbols(raw_text)

def strip_non_testimonial_sections(text: str) -> str:
    """
    Strips out introductory and concluding boilerplate based on PROCEEDINGS and ORDER markers.
    """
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

def split_relevant_text(text, witness_id=1):
    """
    Splits transcript text into an array of dictionaries containing paired Q&A statements:
    [{'text': {'Q': str, 'A': str}, 'witness_id': int, 'stage': str}, ...]
    Ignores attorney objections and judicial colloquy between Q and A.
    """
    relevant_text = strip_non_testimonial_sections(text)
    arr = []

    in_proceeding = False
    proceeding_text = []
    current_stage = "direct_examination"

    pending_q = None
    pending_a = None
    last_turn = None

    def commit_pair():
        nonlocal pending_q, pending_a, last_turn
        if pending_q is not None and pending_a is not None:
            combined_text = f"{pending_q} {pending_a}".lower()
            
            # The 'in' operator natively matches 'objection' inside 'objectionable'
            is_procedural = any(kw in combined_text for kw in procedural_keywords)

            if not is_procedural:
                arr.append({
                    "text": {
                        "Q": pending_q.strip(),
                        "A": pending_a.strip()
                    },
                    "witness_id": witness_id,
                    "stage": current_stage
                })
        
        pending_q = None
        pending_a = None
        last_turn = None

    for line in relevant_text.split('\n'):
        line_s = line.strip()
        if not line_s:
            continue

        # 1. Stage / Section headers (e.g., === CROSS EXAMINATION ===)
        if re.match(r'^=[\s=]+$', line_s):
            if in_proceeding:
                in_proceeding = False
                stage_header = " ".join(proceeding_text).strip().lower()
                
                if "cross" in stage_header:
                    current_stage = "cross_examination"
                elif "re-direct" in stage_header or "redirect" in stage_header:
                    current_stage = "redirect_examination"
                elif "re-cross" in stage_header or "recross" in stage_header:
                    current_stage = "recross_examination"
                elif "direct" in stage_header or "preliminary" in stage_header:
                    current_stage = "direct_examination"
                else:
                    current_stage = stage_header
                    
                proceeding_text = []
            else:
                in_proceeding = True
            continue

        if in_proceeding:
            proceeding_text.append(line_s)
            continue

        # 2. Check for Q. or A. markers
        qna_match = re.match(r'^(Q|A)\.\s*(.*)', line_s)
        if qna_match:
            qna_type = qna_match.group(1)
            text_val = qna_match.group(2).strip()

            if qna_type == 'Q':
                # If a previous valid pair is waiting, commit it
                if pending_q is not None and pending_a is not None:
                    commit_pair()
                
                pending_q = text_val
                pending_a = None
                last_turn = 'Q'

            elif qna_type == 'A':
                pending_a = text_val
                last_turn = 'A'
            continue

        # 3. Speaker interruptions (e.g., ATTY. SMITH:, COURT:, WITNESS:)
        subj_match = re.match(r'^([^a-z:\n]+):(.*)', line_s)
        if subj_match:
            speaker_label = subj_match.group(1).strip().upper()
            after_colon = subj_match.group(2).strip()

            if "WITNESS" in speaker_label:
                witness_reply = re.sub(r'^A\.\s*', '', after_colon).strip()
                if witness_reply:
                    pending_a = witness_reply
                    last_turn = 'A'
                else:
                    last_turn = 'WAITING_FOR_A'
                continue

            if pending_q is not None and pending_a is not None:
                commit_pair()

            last_turn = 'INTERRUPTION'
            continue

        if last_turn == 'A' and pending_a is not None:
            pending_a += " " + line_s
        elif last_turn == 'Q' and pending_q is not None:
            pending_q += " " + line_s

    if pending_q is not None and pending_a is not None:
        commit_pair()

    return arr

if __name__ == "__main__":
    doc_path = "<insert docs path>"
    text = extract_text_from_docx(doc_path)
    
    # Process the text into the paired format
    arr = split_relevant_text(text, witness_id=1)
    
    print(f"Total entries: {len(arr)}")
    for item in arr[:5]: 
        print(item)

    # Convert to DataFrame and download/save csv
    df = pd.DataFrame(arr)
    df.to_csv("excel/output2.csv", index=False, encoding="utf-8-sig")
