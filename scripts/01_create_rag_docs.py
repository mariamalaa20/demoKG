import pandas as pd
import json
from pathlib import Path

# Paths
INPUT_PATH = Path("data/50_medicines.csv")
OUTPUT_PATH = Path("data/rag_docs.jsonl")

def create_rag_documents():
    print("Reading CSV...")
    df = pd.read_csv(INPUT_PATH)

    print(f"Found {len(df)} rows.")

    documents = []

    for idx, row in df.iterrows():
        text_parts = []

        for column in df.columns:
            value = str(row[column]).strip()
            if value and value.lower() != "nan":
                text_parts.append(f"{column}: {value}")

        full_text = "\n\n".join(text_parts)

        document = {
            "id": str(idx),
            "text": full_text,
            "metadata": {
                "row_id": str(idx)
            }
        }

        documents.append(document)

    print("Writing JSONL file...")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print("Done!")
    print(f"Saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    create_rag_documents()
