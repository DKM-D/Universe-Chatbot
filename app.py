import logging
import os

from flask import Flask, jsonify, render_template, request

from chdb import answer_question, create_chat_components


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    app.config["PERSIST_DIRECTORY"] = os.getenv(
        "CHROMA_PERSIST_DIRECTORY", os.path.join(BASE_DIR, "chroma_db")
    )
    app.config["EMBEDDING_MODEL"] = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    app.config["CHAT_MODEL"] = os.getenv("CHAT_MODEL", "llama3.2")
    app.config["RETRIEVAL_RESULTS"] = int(os.getenv("RETRIEVAL_RESULTS", "4"))
    app.config["JSON_AS_ASCII"] = False

    chat_components = None

    def get_chat_components():
        nonlocal chat_components
        if chat_components is None:
            chat_components = create_chat_components(
                persist_directory=app.config["PERSIST_DIRECTORY"],
                embedding_model=app.config["EMBEDDING_MODEL"],
                chat_model=app.config["CHAT_MODEL"],
                results=app.config["RETRIEVAL_RESULTS"],
            )
        return chat_components

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def status():
        try:
            _, _, chunk_count = get_chat_components()
        except RuntimeError:
            return jsonify(
                {
                    "ready": False,
                    "message": "Knowledge base is empty. Build it with python3 chdb.py --build.",
                }
            ), 503
        except Exception:
            app.logger.exception("Unable to initialize the chatbot")
            return jsonify(
                {"ready": False, "message": "The chat service is unavailable."}
            ), 503
        return jsonify({"ready": True, "chunks": chunk_count})

    @app.post("/api/chat")
    def chat():
        if not request.is_json:
            return jsonify({"error": "Send a JSON request with a message field."}), 415

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        message = payload.get("message")
        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "Enter a message before sending."}), 400

        try:
            retriever, chain, _ = get_chat_components()
        except RuntimeError:
            return jsonify(
                {
                    "error": "Knowledge base is empty. Build it with python3 chdb.py --build."
                }
            ), 503
        except Exception:
            app.logger.exception("Unable to initialize the chatbot")
            return jsonify({"error": "The chat service is unavailable."}), 503

        try:
            response = answer_question(message.strip(), retriever, chain)
        except Exception:
            app.logger.exception("Failed to answer chat message")
            return jsonify(
                {
                    "error": "I couldn't reach the chat model. Check that Ollama is running and try again."
                }
            ), 503
        return jsonify(response)

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"error": "Message is too long."}), 413

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
