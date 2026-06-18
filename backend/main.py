import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx


COLAB_URL = os.environ.get("COLAB_URL", "https://37e8-35-252-79-8.ngrok-free.app").rstrip("/")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health():
    return {"status": "ok", "colab_url_set": bool(COLAB_URL)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not COLAB_URL:
        raise HTTPException(
            status_code=503,
            detail="COLAB_URL nao definida. Inicie o backend com a variavel de ambiente COLAB_URL.",
        )
    contents = await file.read()
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{COLAB_URL}/predict",
            files={"file": ("image.jpg", contents, "image/jpeg")},
            timeout=30,
        )
    return response.json()
