"""
RAG Support System — Entry Point

Usage:
    python main.py

Make sure you have:
    - Set OPENAI_API_KEY in your .env file
    - Added your knowledge base to data/knowledge_base.csv
    - Added predefined responses to data/predefined_responses.json
"""

import json
import os
import pandas as pd
from dotenv import load_dotenv

from src.embeddings import create_embeddings, embed_knowledge_base
from src.chatbot import RAGChatbot

load_dotenv()


def main():
    # Load predefined responses
    with open("data/predefined_responses.json", "r", encoding="utf-8") as f:
        predefined_responses = json.load(f)

    response_texts = list(predefined_responses.values())

    # Create embeddings for responses
    print("Creating embeddings for predefined responses...")
    response_embeddings = create_embeddings(response_texts)

    # Initialize chatbot
    bot = RAGChatbot(response_texts, response_embeddings)

    # Interactive loop
    print("\nRAG Support System ready. Type 'quit' to exit.\n")
    while True:
        query = input("User: ").strip()
        if query.lower() in ("quit", "exit"):
            break
        if not query:
            continue

        result = bot.respond(query)
        print(f"Bot [{result['source']} | confidence: {result['confidence_score']:.0%}]: {result['retrieved_response']}\n")

    bot.save_history()


if __name__ == "__main__":
    main()
