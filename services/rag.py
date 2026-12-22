from openai import OpenAI

from models import Answer, Source
from services import llm
from services.embeddings import embed
from services.retrieval import Index


def uncertain() -> Answer:
    return Answer(answer="I don't have enough information in the submitted documents.",
                  sources=[])


def ask(client: OpenAI, index: Index, question: str) -> Answer:
    if not index.chunks:
        return uncertain()
    matches = index.search(embed(client, [question])[0])
    if not matches:
        return uncertain()
    draft = llm.generate(client, question, [chunk.text for chunk in matches])
    if not draft or not draft.answer.strip() or not draft.evidence:
        return uncertain()

    evidence = []
    sources = []
    for item in draft.evidence:
        if not 0 <= item.passage < len(matches):
            return uncertain()
        chunk = matches[item.passage]
        if not item.quote.strip() or item.quote not in chunk.text:
            return uncertain()
        evidence.append({"quote": item.quote, "passage": chunk.text})
        source = Source(document_id=chunk.document_id, chunk_id=chunk.chunk_id)
        if source not in sources:
            sources.append(source)

    if not llm.verify(client, question, draft.answer, evidence):
        return uncertain()
    return Answer(answer=draft.answer, sources=sources)
