import json
import csv
import os

INPUT_FILE = "log/rag_eval_results.json"
OUTPUT_FILE = "data/baseline_scoring.csv"

# Load RAG results
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    results = json.load(f)

rows = []

for r in results:
    rows.append({
        "question": r["question"],
        "type": r["type"],
        "retrieval_correct": "",
        "answer_correct": "",
        "hallucination": "",
        "correct_not_found": ""
    })

os.makedirs("data", exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "question",
            "type",
            "retrieval_correct",
            "answer_correct",
            "hallucination",
            "correct_not_found"
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("Scoring sheet created:", OUTPUT_FILE)