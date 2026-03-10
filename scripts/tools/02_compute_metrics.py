import pandas as pd

df = pd.read_csv("data/baseline_scoring.csv")

# Convert columns to numeric type
df["retrieval_correct"] = pd.to_numeric(df["retrieval_correct"], errors='coerce')
df["answer_correct"] = pd.to_numeric(df["answer_correct"], errors='coerce')
df["hallucination"] = pd.to_numeric(df["hallucination"], errors='coerce')
df["correct_not_found"] = pd.to_numeric(df["correct_not_found"], errors='coerce')

total = len(df)

retrieval_accuracy = df["retrieval_correct"].sum() / total
answer_accuracy = df["answer_correct"].sum() / total
hallucination_rate = df["hallucination"].sum() / total

unanswerable = df[df["type"] == "unanswerable"]
correct_refusal_rate = unanswerable["correct_not_found"].sum() / len(unanswerable)

print("Total questions:", total)##40
print("Retrieval Accuracy:", retrieval_accuracy)##0.3
print("Answer Accuracy:", answer_accuracy)##0.825
print("Hallucination Rate:", hallucination_rate)##0.025
print("Correct Refusal Rate:", correct_refusal_rate)##1.0