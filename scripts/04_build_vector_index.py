import json
import os
from tqdm import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


# ==============================
# Load environment variables
# ==============================
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION")

INPUT_FILE = "data/chunks.jsonl"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"


def main():
    print("🔄 Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    VECTOR_SIZE = model.get_sentence_embedding_dimension()
    print(f"📐 Embedding dimension: {VECTOR_SIZE}")

    print("🔌 Connecting to Qdrant...")
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=300.0
    )

    # ==============================
    # ALWAYS recreate collection
    # ==============================
    print("🧹 Recreating collection...")

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )

    print("📖 Reading chunks...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    print(f"🧠 Embedding {len(chunks)} chunks...")

    points = []
    for idx, chunk in enumerate(tqdm(chunks)):
        embedding = model.encode(
    "passage: " + chunk["text"],
                normalize_embeddings=True
            ).tolist()

        points.append(
            PointStruct(
                id=idx,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "drug_name": chunk["metadata"].get("drug_name"),
                    "parent_doc_id": chunk["metadata"].get("parent_doc_id")
                }
            )
        )

    print("⬆️ Uploading to Qdrant...")
    batch_size = 64

    for i in tqdm(range(0, len(points), batch_size), desc="Uploading batches"):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[i:i + batch_size],
            wait=True
        )

    print("✅ Vector index built successfully!")


if __name__ == "__main__":
    main()
    