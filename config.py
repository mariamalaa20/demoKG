# ==============================
# Config
# ==============================
import os


EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
HF_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

TOP_K = 5
MIN_SCORE = 0.35

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QUESTIONS_FILE = os.path.join(BASE_DIR, "data", "eval_questions.json")
RESULT_FILE = os.path.join(BASE_DIR, "log", "rag_eval_results.json")