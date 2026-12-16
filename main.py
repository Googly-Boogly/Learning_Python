from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()


# Job Application Model
class JobApplication(BaseModel):
    company: str = Field(min_length=1)
    position: str = Field(min_length=1)
    status: str = "Applied"
    salary: int | None = Field(default=None, ge=0)


# Store job applications
job_applications = []


# Create a new job application
@app.post("/applications", status_code=201)
def create_applications(jobapplication: JobApplication):

    new_job_application = {
        "id": max((a["id"] for a in job_applications), default=-1) + 1,
        "company": jobapplication.company,
        "position": jobapplication.position,
        "status": jobapplication.status,
        "salary": jobapplication.salary,
    }

    job_applications.append(new_job_application)

    return new_job_application


# Get all job applications
@app.get("/applications")
def get_applications():
    return job_applications


# Get a specific job application
@app.get("/applications/{application_id}")
def get_application(application_id: int):

    for application in job_applications:
        if application["id"] == application_id:
            return application

    raise HTTPException(
        status_code=404,
        detail="Application not found"
    )


# Replace an existing job application
@app.put("/applications/{application_id}")
def put_applications(application_id: int, jobapplication: JobApplication):

    for index, application in enumerate(job_applications):

        if application["id"] == application_id:

            updated_application = {
                "id": application_id,
                **jobapplication.model_dump()
            }

            job_applications[index] = updated_application

            return updated_application

    raise HTTPException(
        status_code=404,
        detail="Application not found"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)