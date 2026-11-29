import io

import numpy as np
import pytest
from PIL import Image as PILImage

from vintage_estimator.preprocessing import TARGET_SIZE, load_image, preprocess


def test_preprocess_rgb_uint8_to_target_square():
    image = np.zeros((500, 300, 3), dtype=np.uint8)
    result = preprocess(image)

    assert result.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    assert result.dtype == np.uint8


def test_preprocess_grayscale_2d_input():
    image = np.array(PILImage.new("L", (100, 50)))
    result = preprocess(image)

    assert result.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    assert result.dtype == np.uint8


def test_preprocess_rgba_drops_alpha():
    image = np.array(PILImage.new("RGBA", (64, 64), color=(10, 20, 30, 255)))
    result = preprocess(image)

    assert result.shape == (TARGET_SIZE, TARGET_SIZE, 3)


def test_preprocess_float_input_scaled_from_0_255():
    image = np.zeros((30, 30, 3), dtype=np.float64)
    image[..., 0] = 128.0
    result = preprocess(image)

    assert result.dtype == np.uint8
    # красный канал примерно сохраняется при конвертации типа
    assert result.max() > 100


def test_preprocess_uint16_input():
    image = (np.ones((30, 30, 3)) * 40000).astype(np.uint16)
    result = preprocess(image)

    assert result.shape == (TARGET_SIZE, TARGET_SIZE, 3)
    assert result.dtype == np.uint8


def test_preprocess_is_deterministic():
    image = np.random.default_rng(0).integers(0, 256, (100, 200, 3), dtype=np.uint8)
    assert np.array_equal(preprocess(image), preprocess(image))


def test_preprocess_rejects_empty_and_wrong_shapes():
    with pytest.raises(ValueError):
        preprocess(np.zeros((0, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess(np.zeros(5, dtype=np.uint8))
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10, 7), dtype=np.uint8))


def _palette_png(path) -> None:
    image = PILImage.new("P", (2, 2))
    image.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255] + [0, 0, 0] * 253)
    image.putdata([0, 1, 2, 0])
    image.save(path)


def test_load_image_applies_exif_orientation(tmp_path):
    path = tmp_path / "rotated.jpg"
    image = PILImage.new("RGB", (10, 20), color=(200, 10, 10))  # W=10, H=20
    exif = PILImage.Exif()
    exif[0x0112] = 6  # повернуть на 90° по часовой стрелке при показе
    image.save(path, exif=exif)

    loaded = load_image(path)

    # после поворота стороны меняются местами: было 20x10, стало 10x20
    assert loaded.shape == (10, 20, 3)
    assert loaded.dtype == np.uint8


def test_load_image_keeps_palette_colors(tmp_path):
    path = tmp_path / "palette.png"
    _palette_png(path)

    loaded = load_image(path)

    assert loaded.shape == (2, 2, 3)
    assert tuple(loaded[0, 0]) == (255, 0, 0)
    assert tuple(loaded[0, 1]) == (0, 255, 0)
    assert tuple(loaded[1, 0]) == (0, 0, 255)


def test_load_image_accepts_file_like_and_returns_owned_array():
    buffer = io.BytesIO()
    PILImage.new("RGB", (5, 7), color=(1, 2, 3)).save(buffer, format="PNG")
    buffer.seek(0)

    loaded = load_image(buffer)

    assert loaded.shape == (7, 5, 3)
    assert loaded.flags.writeable  # не view в закрытый PIL-буфер
