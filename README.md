# Orbit — Universe & Space Chatbot

A Flask web app for asking questions against the local universe and space
knowledge base. The API retrieves relevant passages from Chroma and asks a
local Ollama model to answer using those passages.

## Run locally

Install the Python requirements and make sure Ollama is running with the
`nomic-embed-text` and `llama3.2` models available:

```bash
python3 -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2
```

Build the vector database once, then start the web server:

```bash
python3 chdb.py --build
python3 app.py
```

Open <http://127.0.0.1:5000>. Place additional PDF or CSV knowledge files in
the project folder or a `pdfs/` folder, then run the build command again to
re-index them.

The app uses Tailwind CSS from its CDN, so the browser needs internet access
to load the styling utilities.

## API

`POST /api/chat` accepts a JSON object and returns the answer with citations:

```json
{"message": "Why does the Moon have phases?"}
```

```json
{
  "answer": "The Moon's phases ...",
  "sources": [
    {"source": "universe_space_knowledge_guide.pdf", "location": "Page 8"}
  ]
}
```

`GET /api/status` reports whether the vector database is ready and how many
passages it contains. Set `CHAT_MODEL`, `EMBEDDING_MODEL`,
`CHROMA_PERSIST_DIRECTORY`, `RETRIEVAL_RESULTS`, or `PORT` to customize the
local service.
