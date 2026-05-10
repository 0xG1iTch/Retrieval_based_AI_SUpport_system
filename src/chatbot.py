import json
from datetime import datetime
from openai import OpenAI
from src.retrieval import search
from src.embeddings import create_embeddings

client = OpenAI()

CHAT_MODEL = "gpt-3.5-turbo"
CONFIDENCE_THRESHOLD = 0.7


class RAGChatbot:
    """
    Confidence-based RAG chatbot.
    Routes queries to retrieval or LLM generation based on match confidence.
    """

    def __init__(self, response_texts: list[str], response_embeddings: list[list[float]]):
        self.response_texts = response_texts
        self.response_embeddings = response_embeddings
        self.conversation_history: list[dict] = []

    def respond(self, user_query: str) -> dict:
        """
        Process a query and return a response.

        - Confidence >= 70%: return retrieved response (fast, cheap)
        - Confidence < 70%: generate with LLM (handles edge cases)
        """
        best_response, confidence = search(
            user_query, self.response_texts, self.response_embeddings
        )

        if confidence >= CONFIDENCE_THRESHOLD:
            final_response = best_response
            source = "retrieved"
        else:
            completion = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": "You are a helpful customer support assistant."},
                    {"role": "user", "content": user_query},
                ],
            )
            final_response = completion.choices[0].message.content
            source = "generated"

        result = {
            "query_text": user_query,
            "retrieved_response": final_response,
            "source": source,
            "confidence_score": confidence,
            "timestamp": datetime.utcnow().isoformat(),
        }
        self.conversation_history.append(result)
        return result

    def save_history(self, path: str = "data/conversation_history.json") -> None:
        """Save conversation history to disk."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.conversation_history, f, ensure_ascii=False, indent=2)
        print(f"History saved to {path}")
