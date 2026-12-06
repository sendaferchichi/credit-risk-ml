from fastapi import FastAPI

app = FastAPI(title="Credit risk API")


@app.get("/health")
def health():
    return {"status": "ok"}