import os
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recommendations.recommendation import LABELS, InvalidInputError, recommend

# Lebih dari ini respons terlalu besar untuk konteks LLM, dan skor di bawahnya sudah tidak relevan.
MAX_TOP_K = 20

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


def image_url(image_path: str) -> str:
    # mis. "2 tier cake/a.webp" -> IMAGE_BASE_URL + "2%20tier%20cake/a.webp"
    return IMAGE_BASE_URL + quote(image_path)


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
