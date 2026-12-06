import base64
import binascii
import os
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chatbot.chat import ChatError, MissingApiKeyError, chat
from classifier.classifier import MAX_IMAGE_BYTES, InvalidImageError, classify
from recommendations.recommendation import LABELS, InvalidInputError, recommend

# Lebih dari ini respons terlalu besar untuk konteks LLM, dan skor di bawahnya sudah tidak relevan.
MAX_TOP_K = 20
# Client mengirim seluruh riwayat tiap request (server tidak menyimpan chat), jadi dibatasi.
MAX_CHAT_MESSAGES = 20
# base64 membuat data 4/3 kali lebih besar. Batas kasar sebelum decode; batas pastinya dicek classifier.
MAX_IMAGE_BASE64_CHARS = MAX_IMAGE_BYTES * 4 // 3 + 4

# Awalan URL gambar, mis. "http://localhost:8000/images/" atau URL CDN. Wajib diisi.
IMAGE_BASE_URL = os.environ.get("IMAGE_BASE_URL", "")
if not IMAGE_BASE_URL:
    raise RuntimeError("IMAGE_BASE_URL wajib diisi, mis. di .env: IMAGE_BASE_URL=http://localhost:8000/images/")
# Folder gambar lokal yang disajikan di /images. Kosongkan kalau gambar sudah di-host di tempat lain.
IMAGE_DIR = os.environ.get("IMAGE_DIR")

app = FastAPI(title="Creemy API")

if IMAGE_DIR:
    app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")


class RecommendRequest(BaseModel):
    query: str = ""
    label: list[str] | None = None
    budget: int | None = Field(default=None, gt=0, description="Rupiah, mis. 200000")
    budget_strict: bool = False
    people: int | None = Field(default=None, ge=1)
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)


class ChatMessage(BaseModel):
    # Tanpa "system": client tidak boleh menyisipkan system prompt sendiri.
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_CHAT_MESSAGES)
    image: str | None = Field(
        default=None,
        max_length=MAX_IMAGE_BASE64_CHARS,
        description="Gambar kue (JPEG/PNG/WebP, maks. 5 MB) untuk pesan terakhir, "
                    "dalam base64 tanpa awalan \"data:image/...;base64,\"",
    )


class ClassifyRequest(BaseModel):
    image: str = Field(
        max_length=MAX_IMAGE_BASE64_CHARS,
        description="Gambar kue (JPEG/PNG/WebP, maks. 5 MB) dalam base64 tanpa awalan \"data:image/...;base64,\"",
    )


def image_url(image_path: str) -> str:
    # mis. "2 tier cake/a.webp" -> IMAGE_BASE_URL + "2%20tier%20cake/a.webp"
    return IMAGE_BASE_URL + quote(image_path)


def decode_image(image_base64: str) -> bytes:
    try:
        return base64.b64decode(image_base64, validate=True)
    except binascii.Error:
        raise HTTPException(status_code=422, detail="image harus berupa base64 yang valid")


@app.post("/recommend")
def recommend_cakes(request: RecommendRequest) -> list[dict]:
    try:
        results = recommend(
            query=request.query,
            label=request.label,
            budget=request.budget,
            budget_strict=request.budget_strict,
            people=request.people,
            top_k=request.top_k,
        )
    except InvalidInputError as error:
        # mis. label tidak dikenal; pesannya sudah berisi daftar label yang valid.
        # ValueError lain (mis. data rusak) dibiarkan jadi 500 karena itu bukan salah pemanggil.
        raise HTTPException(status_code=422, detail=str(error))

    for result in results:
        result["gambar"] = image_url(result["gambar"])
    return results


@app.get("/labels")
def list_labels() -> list[str]:
    return LABELS


@app.post("/chat")
def chat_with_bot(request: ChatRequest) -> dict:
    if request.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="Pesan terakhir harus dari user")

    image = None
    if request.image is not None:
        image = decode_image(request.image)

    messages = [message.model_dump() for message in request.messages]
    try:
        reply, cakes, classification = chat(messages, image)
    except InvalidImageError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except MissingApiKeyError as error:
        raise HTTPException(status_code=503, detail=str(error))
    except ChatError as error:
        raise HTTPException(status_code=502, detail=str(error))

    for cake in cakes:
        cake["gambar"] = image_url(cake["gambar"])
    return {"reply": reply, "cakes": cakes, "classification": classification}


@app.post("/classify")
def classify_image(request: ClassifyRequest) -> dict:
    image = decode_image(request.image)
    try:
        return classify(image)
    except InvalidImageError as error:
        raise HTTPException(status_code=422, detail=str(error))
