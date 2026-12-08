import numpy as np
import pandas as pd
import pytest

from vintage_estimator.classifier import styles
from vintage_estimator.classifier.style import (
    StylePrediction,
    clear_style_reference,
    load_style_reference,
    load_style_reference_files,
    predict_style,
)


@pytest.fixture(autouse=True)
def _clear_reference():
    clear_style_reference()
    yield
    clear_style_reference()


def test_style_taxonomy_is_consistent():
    assert len(styles.STYLE_NAMES) == 12
    assert set(styles.STYLE_GROUPS) == set(styles.STYLE_NAMES)
    assert set(styles.RAW_LABEL_TO_STYLE.values()) <= set(styles.STYLE_NAMES)
    assert styles.GROUP_NAMES
    for style in styles.STYLE_NAMES:
        assert styles.group_for_style(style) in styles.GROUP_NAMES


def test_canonical_style_maps_dataset_labels():
    assert styles.canonical_style("Классика") == "Классика"
    assert styles.canonical_style("Неоклассицизм") == "Классика"
    assert styles.canonical_style("Ар-деко") == "Ар-деко"
    assert styles.canonical_style("шинуазри") == "Восточный"
    assert styles.canonical_style("Древнерусский") == "Народный"
    assert styles.canonical_style("Античный") == "Античность"
    # техники, бренды и темы — не стиль
    assert styles.canonical_style("Деколь") is None
    assert styles.canonical_style("Мейсенский фарфор") is None
    assert styles.canonical_style("Агитационный фарфор") is None
    assert styles.canonical_style("") is None
    assert styles.canonical_style(None) is None


def test_canonical_style_group_maps_to_expected_groups():
    assert styles.canonical_style_group("Ретро") == "Традиционный"
    assert styles.canonical_style_group("Ар-деко") == "Модерн/Ар-деко"
    assert styles.canonical_style_group("Древнерусский") == "Фольклор"
    assert styles.canonical_style_group("Деколь") is None


def test_predict_style_votes_for_nearest_neighbours():
    reference = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.95, 0.05],
        ],
        dtype=np.float32,
    )
    load_style_reference(reference, ["Классика", "Классика", "Восточный", "Восточный"])

    result = predict_style(np.array([0.99, 0.01, 0.0], dtype=np.float32), k=3)

    assert isinstance(result, StylePrediction)
    assert result.style == "Классика"
    assert result.group == "Традиционный"
    assert result.confidence > 0.5
    assert result.candidates[0].style == "Классика"
    assert {candidate.style for candidate in result.candidates} == {"Классика", "Восточный"}


def test_predict_style_returns_none_without_reference():
    assert predict_style(np.zeros(3, dtype=np.float32)) is None


def test_predict_style_rejects_wrong_dim():
    load_style_reference(np.eye(3), ["Классика", "Восточный", "Абстракция"])

    with pytest.raises(ValueError):
        predict_style(np.zeros(8, dtype=np.float32))


def test_predict_style_can_suppress_low_confidence_style():
    reference = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    load_style_reference(reference, ["Классика", "Восточный"])

    result = predict_style(
        np.array([1.0, 1.0], dtype=np.float32),
        k=2,
        min_confidence=0.9,
    )

    assert result.style is None
    assert result.candidates


def test_load_reference_rejects_unknown_style():
    with pytest.raises(ValueError):
        load_style_reference(np.eye(2), ["Неизвестный стиль", "Классика"])


def test_load_reference_does_not_mutate_input():
    reference = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    original = reference.copy()

    load_style_reference(reference, ["Классика", "Восточный"])

    np.testing.assert_array_equal(reference, original)


def test_load_reference_files_roundtrip(tmp_path):
    np.savez(tmp_path / "ref.npz", embeddings=np.eye(2, dtype=np.float32))
    pd.DataFrame(
        {
            "lot_id": ["1", "2"],
            "canon_style": ["Классика", "Восточный"],
            "canon_group": ["Традиционный", "Восточный"],
        }
    ).to_csv(tmp_path / "meta.csv", index=False, encoding="utf-8-sig")

    load_style_reference_files(tmp_path / "ref.npz", tmp_path / "meta.csv")
    result = predict_style(np.array([1.0, 0.0], dtype=np.float32))

    assert result.style == "Классика"
