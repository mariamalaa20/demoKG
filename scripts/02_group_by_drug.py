import pandas as pd
import json
from pathlib import Path

INPUT_CSV = "50_medicines.csv"
OUTPUT_FILE = "data/rag_docs.jsonl"

def main():
    print("Reading CSV...")
    df = pd.read_csv(INPUT_CSV)

    # Normalize column names
    df.columns = [c.lower().strip() for c in df.columns]

    print("Columns detected:", df.columns.tolist())

    # Adjust these if needed
    drug_col = "ilac_adi"
    question_col = "question"
    answer_col = "answer"

    # Group by drug
    grouped = df.groupby(drug_col)

    Path("data").mkdir(exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for drug_name, group in grouped:

            full_text = f"Drug Name: {drug_name}\n\n"

            for _, row in group.iterrows():
                q = str(row[question_col]).strip()
                a = str(row[answer_col]).strip()

                full_text += f"Q: {q}\nA: {a}\n\n"

            doc = {
                "id": str(drug_name),
                "text": full_text,
                "metadata": {
                    "drug_name": drug_name
                }
            }

            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print("Done. Created grouped drug documents.")

if __name__ == "__main__":
    main()