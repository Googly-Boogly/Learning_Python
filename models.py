from pydantic import BaseModel, ConfigDict, Field

from config import MAX_CONTENT


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Document(Request):
    title: str = Field(min_length=1, max_length=200, examples=["FastAPI Tutorial"])
    content: str = Field(min_length=1, max_length=MAX_CONTENT, examples=[
        "FastAPI is a Python framework for building APIs."
    ])


class Question(Request):
    question: str = Field(min_length=1, max_length=1500, examples=["What is FastAPI?"])


class Receipt(BaseModel):
    document_id: int


class Source(Receipt):
    chunk_id: int


class Answer(BaseModel):
    answer: str
    sources: list[Source]
