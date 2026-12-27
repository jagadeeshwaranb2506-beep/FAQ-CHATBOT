"""Localhost Flask server and CLI runner for the NLTK + Cosine Similarity FAQ Chatbot."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from faq_engine import FAQChatbotEngine

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__, static_folder=str(BASE_DIR))
engine = FAQChatbotEngine(faqs_path=BASE_DIR / "faqs.json", download_nltk=False)


@app.after_request
def add_cors_headers(response):
    """Allow index.html to talk to localhost even if opened directly from disk."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.get("/")
@app.get("/index.html")
def serve_index():
    """Serve the root index.html chat interface."""
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/api/health")
def health():
    """Return server health, loaded FAQ count, and NLTK corpus status."""
    return jsonify(
        {
            "status": "ok",
            "faq_count": len(engine.faqs),
            "similarity_threshold": engine.similarity_threshold,
            "nltk": engine.nltk_status,
        }
    )


@app.get("/api/faqs")
def list_faqs():
    """Return all collected FAQs and their distinct categories."""
    categories = sorted({str(faq.get("category", "General")) for faq in engine.faqs})
    return jsonify({"faqs": engine.faqs, "categories": categories})


@app.post("/api/faqs")
def create_faq():
    """Add a new FAQ entry to faqs.json and refresh the TF-IDF index."""
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    answer = str(payload.get("answer", "")).strip()
    category = str(payload.get("category", "General")).strip() or "General"
    raw_keywords = payload.get("keywords", [])

    if isinstance(raw_keywords, str):
        keywords = [k.strip() for k in raw_keywords.split(",") if k.strip()]
    elif isinstance(raw_keywords, list):
        keywords = [str(k).strip() for k in raw_keywords if str(k).strip()]
    else:
        keywords = []

    if not question or not answer:
        return jsonify({"error": "Both 'question' and 'answer' are required."}), 400

    try:
        created = engine.add_faq(
            question=question,
            answer=answer,
            category=category,
            keywords=keywords,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify({"faq": created, "faq_count": len(engine.faqs)}), 201


@app.route("/api/chat", methods=["POST", "OPTIONS"])
def chat():
    """Match a user question to the most similar FAQ using NLP & cosine similarity."""
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True) or {}
    user_query = str(payload.get("question") or payload.get("message") or "").strip()
    result = engine.ask(user_query)
    return jsonify(result)


def run_cli() -> None:
    """Simple terminal chat loop for quick CLI testing."""
    print("NovaTech FAQ Chatbot (CLI mode) - type 'exit' to quit\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        reply = engine.ask(query)
        score = f"{reply['confidence'] * 100:.0f}%"
        print(f"Bot ({score}): {reply['answer']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="FAQ Chatbot Server")
    parser.add_argument("--cli", action="store_true", help="Run interactive CLI chat")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    args = parser.parse_args()

    if args.cli:
        run_cli()
        return

    print(f"FAQ Chatbot running at http://{args.host}:{args.port}/")
    print(f"Also reachable at   http://localhost:{args.port}/")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
