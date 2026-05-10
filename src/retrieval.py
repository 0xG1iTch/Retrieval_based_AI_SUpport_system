from src.embeddings import cosine_similarity, create_embeddings

TOP_K = 3


def search(query: str, response_texts: list[str], response_embeddings: list[list[float]], top_k: int = TOP_K) -> tuple[str, float]:
    """
    Search for the best matching response for a given query.

    Returns:
        best_response (str): The top matching response text
        confidence (float): Normalized confidence score between 0 and 1
    """
    query_embedding = create_embeddings([query.strip().lower()])[0]

    scores = [
        (i, cosine_similarity(query_embedding, r_emb))
        for i, r_emb in enumerate(response_embeddings)
    ]
    scores.sort(key=lambda x: x[1], reverse=True)

    best_idx, best_score = scores[0]
    confidence = (best_score + 1) / 2  # Normalize from [-1, 1] to [0, 1]

    return response_texts[best_idx], round(confidence, 3)


def batch_search(query_texts: list[str], response_texts: list[str], response_embeddings: list[list[float]]) -> list[dict]:
    """Run similarity search for a batch of queries. Used for evaluation."""
    query_embeddings = create_embeddings([q.strip().lower() for q in query_texts])
    results = []

    for q_idx, q_emb in enumerate(query_embeddings):
        scores = [
            (i, cosine_similarity(q_emb, r_emb))
            for i, r_emb in enumerate(response_embeddings)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:TOP_K]

        results.append({
            "query_text": query_texts[q_idx],
            "top_responses": [response_texts[i] for i, _ in top],
            "confidence_scores": [round((s + 1) / 2, 3) for _, s in top],
        })

    return results
