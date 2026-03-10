import json
import pandas as pd
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
hybrid_module = import_module("18_hybrid_medical_rag")
hybrid_rag = hybrid_module.hybrid_rag


# ==============================
# Load questions
# ==============================

# Get the project root directory (parent of scripts folder)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
eval_questions_path = os.path.join(project_root, "data", "eval_questions.json")

with open(eval_questions_path, "r", encoding="utf-8") as f:
    data = json.load(f)

questions = data["questions"]


# ==============================
# Run Hybrid RAG
# ==============================

results = []

for q in questions:

    question = q["question"]
    q_type = q["type"]

    print("\n==============================")
    print("Question:", question)

    try:
        answer = hybrid_rag(question)
    except Exception as e:
        answer = f"ERROR: {str(e)}"

    print("Answer:", answer)

    results.append({
        "question": question,
        "type": q_type,
        "answer": answer
    })


# ==============================
# Save results
# ==============================

df = pd.DataFrame(results)

df.to_csv("hybrid_answers.csv", index=False, encoding="utf-8")

print("\nSaved results to hybrid_answers.csv")