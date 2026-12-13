from fastapi import FastAPI

app = FastAPI(title="ClinCode coder-api scaffold")


@app.get("/health")
def health() -> dict[str, str]:
    return {"service": "coder-api", "status": "scaffold-only"}