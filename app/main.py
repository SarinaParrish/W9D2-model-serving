from fastapi import FastAPI

app = FastAPI(title="W9D2 Model Serving")


@app.get("/health")
def health():
    return {"status": "ok"}
