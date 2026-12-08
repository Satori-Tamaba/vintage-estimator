"""HTTP-слой: принимает фото от пользователя и отдаёт результат пайплайна.

Это точка входа "User -> API" со схемы (imgs/img.png). Внутренние контракты
между модулями описаны в schemas.py и из дataclass-ов не выходят наружу —
здесь они превращаются в обычный JSON через response_model.
"""

import io
import os
from typing import Annotated
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool
from PIL import Image as PILImage
from pydantic import BaseModel, Field

from vintage_estimator.api.pipeline import estimate
from vintage_estimator.price_prediction import PriceMethod
from vintage_estimator.preprocessing import load_image


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    data_dir = os.environ.get("VINTAGE_CATALOG_DIR")
    if data_dir:
        from vintage_estimator.api.runtime import initialize_catalog

        initialize_catalog(data_dir)
    yield


app = FastAPI(title="vintage-estimator", lifespan=lifespan)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024


class RetrievedItemResponse(BaseModel):
    item_id: str
    score: float
    price: float | None = None
    title: str | None = None
    image_url: str | None = None


class StyleCandidateResponse(BaseModel):
    style: str
    confidence: float


class EstimationResponse(BaseModel):
    item: str
    style: str | None
    style_group: str | None = None
    style_confidence: float = 0.0
    style_candidates: list[StyleCandidateResponse] = Field(default_factory=list)
    price: float | None
    price_range: tuple[float, float] | None = None
    similar_items: list[RetrievedItemResponse]


@app.post("/estimate", response_model=EstimationResponse)
async def estimate_endpoint(
    file: UploadFile = File(...),
    top_k: Annotated[int, Query(ge=1, le=100)] = 5,
    price_method: PriceMethod = "median",
) -> EstimationResponse:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"неподдерживаемый тип файла: {file.content_type}",
        )

    data = await file.read(MAX_IMAGE_SIZE_BYTES + 1)
    if len(data) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"файл больше {MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} МБ",
        )

    try:
        # load_image применяет EXIF-поворот и RGB-конверсию — тот же путь,
        # что у CLI и сборки каталога, поэтому запрос и каталог совместимы.
        image = load_image(io.BytesIO(data))
    except (
        PILImage.UnidentifiedImageError,
        OSError,
        ValueError,
        PILImage.DecompressionBombError,
    ) as exc:
        raise HTTPException(status_code=400, detail=f"не удалось прочитать изображение: {exc}") from exc

    result = await run_in_threadpool(estimate, image, top_k=top_k, price_method=price_method)

    return EstimationResponse(
        item=result.item,
        style=result.style,
        style_group=result.style_group,
        style_confidence=result.style_confidence,
        style_candidates=[
            StyleCandidateResponse(style=style, confidence=confidence)
            for style, confidence in result.style_candidates
        ],
        price=result.price,
        price_range=result.price_range,
        similar_items=[
            RetrievedItemResponse(
                item_id=i.item_id,
                score=i.score,
                price=i.price,
                title=i.title,
                image_url=i.image_url,
            )
            for i in result.similar_items
        ],
    )
