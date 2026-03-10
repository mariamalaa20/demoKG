import json
from pathlib import Path

INPUT_FILE = "data/rag_docs.jsonl"
OUTPUT_FILE = "data/chunks.jsonl"

CHUNK_SIZE = 1200      # characters
CHUNK_OVERLAP = 200    # overlap for context continuity

def chunk_text(text, chunk_size, overlap):
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


def main():
    print("Reading grouped documents...")

    Path("data").mkdir(exist_ok=True)

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]

    chunk_counter = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for doc in docs:
            drug_name = doc["metadata"]["drug_name"]
            text = doc["text"]

            chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

            for i, chunk in enumerate(chunks):
                chunk_doc = {
                    "chunk_id": f"{drug_name}_{i}",
                    "text": chunk,
                    "metadata": {
                        "drug_name": drug_name,
                        "parent_doc_id": doc["id"]
                    }
                }

                out.write(json.dumps(chunk_doc, ensure_ascii=False) + "\n")
                chunk_counter += 1

    print(f"Created {chunk_counter} chunks.")
    print("Saved to data/chunks.jsonl")


if __name__ == "__main__":
    main()