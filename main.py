import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from openai import OpenAI
from dotenv import load_dotenv


from pydantic import BaseModel, Field



def get_current_tasks():
    return [
        {"id": 1, "description": "Research AI safety"},
        {"id": 2, "description": "Build FastAPI backend"}
    ]


def get_task_status(task_id: int):
    tasks = {
        1: "completed",
        2: "in_progress"
    }

    return tasks.get(task_id, "not_found")

def main(inputt: str):
    load_dotenv()
    client = OpenAI()

    response = client.responses.create(
        model="gpt-5.4-mini",
        input=f""
    )

    print(response.output_text)

if __name__ == "__main__":
    analyze_candidate("name = Alex, skills['Python', 'JavaScript', 'Java'], experience_years=4, recommendation='Python, FastAPI')")