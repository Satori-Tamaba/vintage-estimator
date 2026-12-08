"""Предсказание стиля по CLIP-эмбеддингу через kNN по размеченным фото.

Zero-shot текстовые промпты для стиля на этом датасете работают хуже
простого majority-ответа (12.5% top-1 против 34%), поэтому стиль
определяется голосованием ближайших размеченных изображений.

Reference — отдельный артефакт ``data/style_reference.npz`` + CSV.
Он не связан с каталогом retriever: тот содержит только kitchen-лоты,
а для стиля используются все размеченные фото (interior + kitchen).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from vintage_estimator.classifier.styles import STYLE_GROUPS, group_for_style

DEFAULT_K = 10
"""Сколько ближайших соседей голосуют за стиль."""

DEFAULT_TEMPERATURE = 0.05
"""Температура softmax по косинусным сходствам.

CLIP-сходства лежат в узком диапазоне (~0.5–0.9), поэтому маленькая
температура нужна, чтобы веса ближайших соседей не уравнивались.
"""

MAX_CANDIDATES = 3
"""Сколько стилей возвращаем в top-3."""


@dataclass(frozen=True)
class StyleCandidate:
    """Один стиль-кандидат и его доля веса среди top-k соседей."""

    style: str
    confidence: float


@dataclass(frozen=True)
class StylePrediction:
    """Результат predict_style()."""

    style: str | None
    group: str | None
    confidence: float
    candidates: tuple[StyleCandidate, ...]


_lock = threading.Lock()
_embeddings: np.ndarray | None = None
_styles: np.ndarray | None = None
_style_to_group: dict[str, str] | None = None


def load_style_reference(
    embeddings: np.ndarray,
    styles: Sequence[str],
    groups: Sequence[str] | None = None,
) -> None:
    """Подключает reference-матрицу размеченных фото.

    ``embeddings`` — N x D, ``styles`` — N канонических стилей из
    :mod:`vintage_estimator.classifier.styles`. Строки нормализуются по L2;
    входной массив не изменяется.
    """
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("ожидается матрица эмбеддингов NxD, N > 0, D > 0")
    if not np.isfinite(matrix).all():
        raise ValueError("эмбеддинги стилей должны быть конечными")

    labels = np.asarray(list(styles), dtype=object)
    if labels.ndim != 1 or labels.shape[0] != matrix.shape[0]:
        raise ValueError("число стилей не совпадает с числом эмбеддингов")

    if groups is None:
        group_labels = np.array([group_for_style(str(style)) for style in labels], dtype=object)
    else:
        group_labels = np.asarray(list(groups), dtype=object)
        if group_labels.shape != labels.shape:
            raise ValueError("число групп не совпадает с числом стилей")

    if any(not isinstance(group, str) for group in group_labels):
        unknown = sorted(
            {str(style) for style, group in zip(labels, group_labels) if not isinstance(group, str)}
        )
        raise ValueError(f"неизвестные стили без группы: {unknown}")

    # Нормализуем копию: retriever уже требует, чтобы эмбеддинги лежали
    # на единичной сфере, и здесь держим тот же контракт.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("эмбеддинги стилей не должны быть нулевыми")
    normalized = np.ascontiguousarray(matrix / norms, dtype=np.float32)

    style_to_group = {
        str(style): str(group) for style, group in zip(labels, group_labels)
    }
    with _lock:
        global _embeddings, _styles, _style_to_group
        _embeddings = normalized
        _styles = labels
        _style_to_group = style_to_group


def load_style_reference_files(npz_path: str | Path, metadata_path: str | Path) -> None:
    """Загружает reference из файлов, которые пишет build_style_reference.py."""
    npz_path = Path(npz_path)
    metadata_path = Path(metadata_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"нет файла reference-эмбеддингов: {npz_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"нет файла метаданных стилей: {metadata_path}")

    with np.load(npz_path, allow_pickle=False) as archive:
        embeddings = archive["embeddings"]

    metadata = pd.read_csv(metadata_path, encoding="utf-8-sig", dtype={"lot_id": str})
    required = {"canon_style"}
    if not required.issubset(metadata.columns):
        raise ValueError("метаданные стилей должны содержать canon_style")
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"метаданные ({len(metadata)} строк) не совпадают с эмбеддингами "
            f"({embeddings.shape[0]} векторов)"
        )

    groups = metadata["canon_group"].tolist() if "canon_group" in metadata.columns else None
    load_style_reference(embeddings, metadata["canon_style"].tolist(), groups)


def clear_style_reference() -> None:
    """Сбрасывает reference. Нужно тестам и горячей перезагрузке."""
    with _lock:
        global _embeddings, _styles, _style_to_group
        _embeddings = None
        _styles = None
        _style_to_group = None


def predict_style(
    embedding: np.ndarray,
    k: int = DEFAULT_K,
    temperature: float = DEFAULT_TEMPERATURE,
    min_confidence: float = 0.0,
) -> StylePrediction | None:
    """Предсказывает стиль по CLIP-эмбеддингу.

    Возвращает ``None``, если reference ещё не загружен: стиль — не
    обязательная часть пайплайна, и его отсутствие не должно ломать API.
    """
    with _lock:
        embeddings = _embeddings
        styles = _styles
        style_to_group = _style_to_group

    if embeddings is None or styles is None or style_to_group is None:
        return None

    vector = np.asarray(embedding, dtype=np.float32)
    if vector.ndim != 1:
        raise ValueError(f"predict_style() ждёт вектор, пришло shape={vector.shape}")
    if vector.shape[0] != embeddings.shape[1]:
        raise ValueError(
            f"predict_style() ждёт эмбеддинг размерности {embeddings.shape[1]}, "
            f"пришло {vector.shape[0]}"
        )
    if not np.isfinite(vector).all():
        raise ValueError("эмбеддинг стиля должен быть конечным")
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("эмбеддинг стиля не должен быть нулевым")
    vector = vector / norm

    if k < 1:
        raise ValueError("k должен быть положительным")
    if temperature <= 0:
        raise ValueError("temperature должна быть положительной")

    k = min(int(k), len(styles))

    similarities = embeddings @ vector
    nearest = np.argpartition(-similarities, k - 1)[:k]
    nearest = nearest[np.argsort(-similarities[nearest])]

    top_similarities = similarities[nearest]
    weights = np.exp((top_similarities - top_similarities.max()) / temperature)
    weights /= weights.sum()

    style_weights: dict[str, float] = {}
    for index, weight in zip(nearest, weights):
        style = str(styles[index])
        style_weights[style] = style_weights.get(style, 0.0) + float(weight)

    group_weights: dict[str, float] = {}
    for style, weight in style_weights.items():
        group = style_to_group.get(style) or STYLE_GROUPS.get(style)
        if group is not None:
            group_weights[group] = group_weights.get(group, 0.0) + weight

    ordered_styles = sorted(style_weights.items(), key=lambda item: (-item[1], item[0]))
    ordered_groups = sorted(group_weights.items(), key=lambda item: (-item[1], item[0]))

    top_style, top_confidence = ordered_styles[0]
    top_group = ordered_groups[0][0] if ordered_groups else None
    if top_confidence < min_confidence:
        top_style = None

    candidates = tuple(
        StyleCandidate(style=style, confidence=confidence)
        for style, confidence in ordered_styles[:MAX_CANDIDATES]
    )
    return StylePrediction(
        style=top_style,
        group=top_group,
        confidence=float(top_confidence),
        candidates=candidates,
    )
