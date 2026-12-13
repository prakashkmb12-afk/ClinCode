from fastapi import FastAPI

app = FastAPI(title="ClinCode document-intake scaffold")


@app.get("/health")
def health() -> dict[str, str]:
    return {"service": "document-intake", "status": "scaffold-only"}