import os
import sqlite3
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from config import DATABASE
from models import Answer, Document, Question, Receipt
from services.chunking import split_text
from services.embeddings import ModelFailure, embed
from services.rag import ask
from services.retrieval import Index


def create_app(path: str = DATABASE, client: OpenAI | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.index = Index(path)
        key = os.getenv("OPENAI_API_KEY", "").strip()
        app.state.client = client
        if client is None and key:
            app.state.client = OpenAI(api_key=key, timeout=30, max_retries=1)
        try:
            yield
        finally:
            if client is None and app.state.client:
                app.state.client.close()

    app = FastAPI(title="AI Document Assistant", lifespan=lifespan)

    def provider() -> OpenAI:
        if app.state.client is None:
            raise HTTPException(503, "Set OPENAI_API_KEY and restart the server.")
        return app.state.client

    async def upstream_error(request, exc):
        return JSONResponse({"detail": "AI service failed. Try again later."}, status_code=502)

    for error in (OpenAIError, ModelFailure, ValidationError):
        app.add_exception_handler(error, upstream_error)

    @app.exception_handler(sqlite3.Error)
    async def storage_error(request, exc):
        return JSONResponse({"detail": "Document storage unavailable."}, status_code=503)

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.post("/documents", status_code=201)
    def add_document(doc: Document) -> Receipt:
        chunks = split_text(doc.content)
        vectors = embed(provider(), chunks)
        return Receipt(document_id=app.state.index.add(doc, chunks, vectors))

    @app.post("/ask")
    def answer_question(body: Question) -> Answer:
        return ask(provider(), app.state.index, body.question)

    return app


app = create_app()
