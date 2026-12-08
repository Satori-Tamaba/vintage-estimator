"""Доказывает, что контракты между модулями стыкуются, не дожидаясь реализации.

Каждая стадия пайплайна подменяется заглушкой, которая возвращает
данные нужной формы (см. schemas.py). Если кто-то поменяет сигнатуру
своей функции несовместимо с этим тестом — пайплайн сломается здесь,
а не в рантайме у пользователя.
"""

import numpy as np

from vintage_estimator.api import pipeline
from vintage_estimator.schemas import ClassificationResult, PricePrediction, RetrievedItem


def test_pipeline_wires_all_stages_together(monkeypatch):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    processed = np.zeros((2, 2, 3), dtype=np.float32)
    embedding = np.zeros(8, dtype=np.float32)
    classification = ClassificationResult(
        category="vase",
        style="Ар-деко",
        confidence=0.9,
        style_group="Модерн/Ар-деко",
        style_confidence=0.7,
        style_candidates=(("Ар-деко", 0.7), ("Модерн", 0.2)),
    )
    similar_items = [RetrievedItem(item_id="1", score=0.95, price=1000.0, title="Ваза")]
    prediction = PricePrediction(price=1200.0, price_range=(1000.0, 1400.0))

    monkeypatch.setattr(pipeline, "preprocess", lambda img: processed)
    monkeypatch.setattr(pipeline, "encode", lambda img: embedding)
    monkeypatch.setattr(pipeline, "classify", lambda emb: classification)
    monkeypatch.setattr(pipeline, "retrieve", lambda emb, top_k=5: similar_items)
    monkeypatch.setattr(pipeline, "predict_price", lambda cls, items, *, method: prediction)

    result = pipeline.estimate(image, top_k=3)

    assert result.item == "vase"
    assert result.style == "Ар-деко"
    assert result.style_group == "Модерн/Ар-деко"
    assert result.style_confidence == 0.7
    assert result.style_candidates == (("Ар-деко", 0.7), ("Модерн", 0.2))
    assert result.price == 1200.0
    assert result.price_range == (1000.0, 1400.0)
    assert result.similar_items == similar_items


def test_pipeline_retrieves_more_neighbours_for_price_than_for_display(monkeypatch):
    """Цена считается по PRICE_K соседям, даже если в ответе просят меньше."""
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    classification = ClassificationResult(category="vase", confidence=0.9)
    calls = {}

    def fake_retrieve(embedding, top_k=5):
        calls["top_k"] = top_k
        return [
            RetrievedItem(item_id=str(i), score=1.0, price=100.0)
            for i in range(20)
        ]

    monkeypatch.setattr(pipeline, "preprocess", lambda img: img)
    monkeypatch.setattr(pipeline, "encode", lambda img: np.zeros(8, dtype=np.float32))
    monkeypatch.setattr(pipeline, "classify", lambda emb: classification)
    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)

    result = pipeline.estimate(image, top_k=3)

    assert calls["top_k"] == pipeline.PRICE_K
    assert len(result.similar_items) == 3
