import numpy as np
import pytest

from vintage_estimator.classifier import canonical_category, classify
from vintage_estimator.classifier.categories import (
    CATEGORIES,
    CATEGORY_NAMES,
    RAW_LABEL_TO_CATEGORY,
    UNRECOGNIZED_LABELS,
)
from vintage_estimator.encoder import EMBEDDING_DIM

# --- чистка меток датасета: модель не нужна, гоняются всегда ---


def test_categories_table_is_consistent():
    """Целостность таблицы: у каждой категории есть непустые промпты,
    а маппинг не ссылается на неизвестные категории."""
    for name, prompts in CATEGORIES.items():
        assert name in CATEGORY_NAMES
        assert prompts and all(p.strip() for p in prompts)
    assert set(RAW_LABEL_TO_CATEGORY.values()) <= set(CATEGORY_NAMES)
    assert UNRECOGNIZED_LABELS


def test_canonical_category_maps_dirty_dataset_labels():
    assert canonical_category("Кружка") == "Кружка"
    assert canonical_category("Селёдочница") == canonical_category("Селедочница")
    assert canonical_category("сервииз") == "Сервиз"
    assert canonical_category("Ваза-солифлёр") == "Ваза"
    assert canonical_category("Кукла-хаката") == "Кукла"
    assert canonical_category("Маслёнка") == "Маслёнка"
    assert canonical_category("Малыш") is None  # обрывок заголовка
    assert canonical_category("") is None
    assert canonical_category(None) is None


def test_classify_fills_style_fields_from_style_predictor(monkeypatch):
    """classify() — единственное место, где категория и стиль склеиваются
    в ClassificationResult. Подменяем CLIP и kNN, чтобы не грузить веса."""
    from vintage_estimator.classifier import classifier as classifier_module
    from vintage_estimator.classifier.style import StyleCandidate, StylePrediction

    text_matrix = np.eye(2, dtype=np.float32)
    monkeypatch.setattr(
        classifier_module,
        "_text_embeddings",
        lambda: (("Ваза", "Тарелка"), text_matrix, 1.0),
    )
    monkeypatch.setattr(
        classifier_module,
        "predict_style",
        lambda embedding: StylePrediction(
            style="Ар-деко",
            group="Модерн/Ар-деко",
            confidence=0.7,
            candidates=(
                StyleCandidate("Ар-деко", 0.7),
                StyleCandidate("Модерн", 0.2),
            ),
        ),
    )

    result = classifier_module.classify(np.array([1.0, 0.0], dtype=np.float32))

    assert result.category == "Ваза"
    assert result.style == "Ар-деко"
    assert result.style_group == "Модерн/Ар-деко"
    assert result.style_confidence == 0.7
    assert result.style_candidates == (("Ар-деко", 0.7), ("Модерн", 0.2))


# --- сам классификатор: нужны веса CLIP ---


def _sample_embedding(seed: int = 0) -> np.ndarray:
    """Детерминированный вектор единичной длины; сам CLIP не нужен —
    classify() перемножает матрицу text-эмбедингов на вектор."""
    rng = np.random.default_rng(seed)
    vector = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    return vector / np.linalg.norm(vector)


@pytest.mark.slow
def test_classify_returns_valid_category_and_confidence():
    from vintage_estimator.classifier.style import clear_style_reference

    clear_style_reference()
    result = classify(_sample_embedding())

    assert result.category in CATEGORY_NAMES
    assert 0.0 <= result.confidence <= 1.0
    assert result.style is None  # reference стилей не загружен


@pytest.mark.slow
def test_classify_prefers_vector_warm_towards_its_prompts():
    """Вектор «близкий» к промптам категории даёт argmax этой категории:
    усредняем text-эмбединги промптов «Ваза» и подаём как image embedding."""
    from vintage_estimator.encoder import clip_model

    prompts = CATEGORIES["Ваза"]
    vase = clip_model.embed_texts(list(prompts)).mean(axis=0)
    vase /= np.linalg.norm(vase)

    result = classify(vase.astype(np.float32))
    assert result.category == "Ваза"
    assert result.confidence > 0.3


@pytest.mark.slow
def test_classify_rejects_wrong_dim():
    with pytest.raises(ValueError):
        classify(np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError):
        classify(np.zeros((2, EMBEDDING_DIM), dtype=np.float32))
