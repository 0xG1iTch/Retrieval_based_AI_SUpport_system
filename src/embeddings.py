import json
import numpy as np
from openai import OpenAI

client = OpenAI()

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 128


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """Create embeddings for a list of texts in batches."""
    all_embeddings = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend([d.embedding for d in response.data])
    return all_embeddings


def embed_knowledge_base(knowledge_df, save_path: str = "data/knowledge_embeddings.json") -> list[dict]:
    """Embed all documents in the knowledge base and save to disk."""
    documents = knowledge_df["document_text"].astype(str).tolist()
    print(f"Embedding {len(documents)} documents...")
    embeddings = create_embeddings(documents)

    knowledge_embeddings = [
        {
            "document_id": int(row["document_id"]),
            "document_text": row["document_text"],
            "embedding_vector": embeddings[i],
            "metadata": {"source": "knowledge_base"},
        }
        for i, (_, row) in enumerate(knowledge_df.iterrows())
    ]

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(knowledge_embeddings, f, ensure_ascii=False, indent=2)

    print(f"Saved embeddings to {save_path}")
    return knowledge_embeddings


def load_embeddings(path: str) -> list[dict]:
    """Load precomputed embeddings from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
