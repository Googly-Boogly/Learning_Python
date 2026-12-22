import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from openai import OpenAI
from dotenv import load_dotenv


from pydantic import BaseModel, Field


class CandidateAnalysis(BaseModel):
    name: str
    skills: list[str]
    experience_years: int = Field(ge=0)
    recommendation: str


def main():
    load_dotenv()

    client = OpenAI()
    response = client.responses.create(
    model="gpt-6-luna",
    input="Explain what a REST API is in two sentences."
    )

    print(response.output_text)

def ask_ai(question: str):
    client = OpenAI()
    response = client.responses.create(
    model="gpt-6-luna",
    input=question
    )

def summarize_text(text: str) -> str:
    load_dotenv()
    client = OpenAI()

    response = client.responses.create(
    model="gpt-6-luna",
    input=f"summarize this text: {text}"
    )

    print(response.output_text)
    return response.output_text

def analyze_candidate(resume: str) -> CandidateAnalysis:
    load_dotenv()
    client = OpenAI()

    response = client.responses.create(
        model="gpt-6-luna",
        input=f"analyze this candidate. Make your response into a json format with name: str, skills: List[str], experience_years: int, and recommendation: str: {resume}"
    )
    print(response.output_text)
    candidate = json.loads(response.output_text)
    returnn = CandidateAnalysis(name=candidate["name"], skills=list(candidate["skills"]), experience_years=int("experience_years"), recommendation=candidate["recommendation"] )
    return returnn


if __name__ == "__main__":
    analyze_candidate("name = Alex, skills['Python', 'JavaScript', 'Java'], experience_years=4, recommendation='Python, FastAPI')")