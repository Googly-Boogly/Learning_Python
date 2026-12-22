# AI Document Assistant

A local FastAPI backend that answers questions using plain text you submit.
Python 3.12 is the tested version. Run commands from the extracted project directory.

## Start on Ubuntu

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Tests use temporary databases and a mock HTTP transport. They require no key.
For real requests, open the included hidden file `.env` in a local editor
and put your API key after `OPENAI_API_KEY=`. If the file is missing, copy
`../../.env.example` to `.env` first. Existing environment variables take precedence.
Keep your key private. Restart the server after changing settings.

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Five-minute demo

Open [Swagger UI](http://127.0.0.1:8000/docs). Expand a route, click **Try it out**,
edit the request if needed, and click **Execute**. Start with an empty database.

1. Run **GET /health**. Expect HTTP 200 and `{"status":"healthy"}`. This checks
   the server process only. It works without an API key.
2. Run **POST /documents** with the following JSON. Expect HTTP 201 and a new
   integer document ID. Paste plain text into the content field.

   ```json
   {"title":"FastAPI Tutorial","content":"FastAPI is a Python framework for building APIs. The tutorial project is called Blue Finch."}
   ```

3. Run **POST /ask** with `{"question":"What is the tutorial project called?"}`.
   A supported response should identify Blue Finch and cite the returned
   document ID and chunk 0. Wording may vary.
4. Ask `{"question":"Who founded the Blue Finch project?"}`. Expect
   `{"answer":"I don't have enough information in the submitted documents.","sources":[]}`.
5. Press Ctrl+C, restart with the same command and repeat step 3 without
   reposting the document. SQLite retains the text and vectors.

## Follow a request through the code

- **main.py** defines the routes and opens the index at startup. **models.py**
  rejects blank strings, extra fields and invalid types. Limits after trimming
  are 200 characters for titles, 50,000 for content and 1,500 for questions.
- **services/chunking.py** creates windows of up to 1,000 characters with
  150 characters of overlap before trimming. A long word can span windows.
- **services/embeddings.py** batches each document into one embedding request
  and normalizes the returned vectors. **services/retrieval.py** commits the
  document, metadata, chunks and vectors together. On restart it reloads
  matching-model vectors into NumPy. A query returns up to four chunks with
  cosine similarity of at least 0.20. This starting threshold needs evaluation
  on your own data. Similarity alone cannot establish support.
- **services/rag.py** coordinates retrieval and the two calls in **services/llm.py**.
  The first produces a draft with verbatim quotes. Python checks that each
  passage index exists and each quote occurs in that passage. It maps indexes
  to stored document and zero-based chunk IDs. The second call asks the same
  model to check all claims against the quoted passages. A real quote about
  Python cannot establish who founded Blue Finch. Failed evidence checks
  produce uncertainty with no citations. Both model calls can make mistakes.
  Review original text for important answers.

To inspect a citation locally, run this from the project directory with the
IDs from the response and the default database path.

```bash
python - <<'PY'
import sqlite3
db = sqlite3.connect("documents.sqlite3")
print(db.execute("SELECT text FROM chunks WHERE document_id=? AND chunk_id=?", (1, 0)).fetchone())
db.close()
PY
```

## Operating limits

Use one worker on localhost. All callers share one collection and there is no
authentication. The SQLite file is unencrypted. Live calls send document chunks
and questions to OpenAI and may incur charges. Each question uses at most one
embedding request and two model requests before retries. The app sends retrieved
text as untrusted JSON data, keeps higher-priority instructions separate, gives
the model no tools and never executes retrieved code. Prompt injection remains
possible. Treat output as plain text. Before exposing the service, add access
controls, per-user isolation, rate limits and a request byte limit before JSON parsing.

HTTP 422 means invalid input. HTTP 502 indicates an upstream failure or unusable
model response. HTTP 503 indicates missing configuration or unavailable storage.
To start a separate collection, set DATABASE_PATH to a new writable SQLite
filename and restart. Keep the same embedding model for a collection.
