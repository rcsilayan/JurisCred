import os
import sys
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from docx_Preprocessing import extract_text_from_docx, split_relevant_text
from JurisCred_architecture import assess_document, get_device, init_models

load_dotenv()

def select_docx_file():
    """Prompts the user to select a .docx transcript via native file dialog (with CLI fallback)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(title="Select Witness Transcript (.docx)",filetypes=[("Word Documents", "*.docx"), ("All Files", "*.*")])
        root.destroy()
        if selected:
            path = Path(selected).expanduser().resolve()
            if path.is_file() and path.suffix.lower() == ".docx":
                return str(path)
            raise ValueError(f"Selected file is not a valid .docx file: {path}")
    except Exception as dialog_err:
        print(f"File picker unavailable or cancelled ({dialog_err}). Switching to manual path input.")
    while True:
        raw = input("Enter path to transcript (.docx): ").strip().strip('"').strip("'")
        path = Path(raw).expanduser().resolve()
        if path.is_file() and path.suffix.lower() == ".docx":
            return str(path)
        print(f"Invalid .docx file path: '{raw}'. Please try again.")

def select_output_folder():
    """Prompts the user to select an output folder via native dialog (with CLI fallback)."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected_dir = filedialog.askdirectory(title="Select Folder to Save Assessment Excel File",mustexist=False)
        root.destroy()
        if selected_dir:
            out_dir = Path(selected_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            return str(out_dir)
    except Exception as dialog_err:
        print(f"Folder picker unavailable or cancelled ({dialog_err}). Switching to manual folder input.")

    while True:
        raw = input("Enter output folder path: ").strip().strip('"').strip("'")
        if not raw:
            print("Output folder path cannot be empty.")
            continue
        out_dir = Path(raw).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        return str(out_dir)

def main():
    if not os.getenv("HF_TOKEN"):
        print("WARNING: HF_TOKEN not found in .env. Private Hugging Face repositories may fail to load.")
        print("Please ensure you have a valid HF_TOKEN in your .env file for full functionality.")
        return
    print("Select (.docx) file transcript for assessment")
    docx_file_path = select_docx_file()
    docx_title = Path(docx_file_path).stem
    print(f"Selected transcript: {docx_file_path}")
    while True:
        witness_id = input("Enter Witness ID: ").strip()
        try:
            witness_id = int(witness_id)
            break
        except ValueError:
            print("Witness ID must be a whole number. Please try again.")
            continue
    print("\nSelect output folder for the assessment Excel file")
    output_folder = select_output_folder()
    assess_save_path = str(Path(output_folder) / f"assessment_{docx_title}.xlsx")
    print(f"Output file will be saved to: {assess_save_path}")
    print("\nExtracting and segmenting transcript...")
    transcript_text = extract_text_from_docx(docx_file_path)
    arr = split_relevant_text(transcript_text, witness_id)
    if not arr:
        print(f"Error: No Q&A turns were extracted for Witness ID {witness_id} from '{docx_file_path}'.")
        sys.exit(1)
    df = pd.DataFrame(arr)
    df["question"] = df["text"].apply(lambda x: x.get("Q") if isinstance(x, dict) else None)
    df["answer"] = df["text"].apply(lambda x: x.get("A") if isinstance(x, dict) else None)
    df = df.drop(columns=["text"])
    if len(df[df["witness_id"] == witness_id]) == 0:
        print(f"Error: No records matched Witness ID {witness_id}.")
        sys.exit(1)
    print("\nLoading models from Hugging Face Hub")
    device = get_device("cuda")
    NLI_models, NLI_tokenizers, Cred_model, Cred_tokenizer = init_models(device)
    print(f"Models loaded successfully on device: {device}")
    while True:
        choice = input("Enable SHAP explainability? (y/n) [default: n]: ").strip().lower()
        if choice in ("y", "yes"):
            explain = True
            break
        elif choice in ("n", "no", ""):
            explain = False
            break
        else:
            print("Invalid input. Please enter 'y' or 'n'.")
    print(f"\nSHAP explainability is {'enabled' if explain else 'disabled'}.")
    print(f"\nAssessing {len(df)} Q&A turns for Witness ID {witness_id}")
    df_assess = assess_document(df_unlabeled=df,output_excel_path=assess_save_path,NLI_model=NLI_models,NLI_tokenizer=NLI_tokenizers,Cred_model=Cred_model,Cred_tokenizer=Cred_tokenizer,k=18,device=device, explain=explain)
    print(f"\nDone Assessed {len(df_assess)} Q&A turns saved in {assess_save_path}")

if __name__ == "__main__":
    main()