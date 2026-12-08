"""Сборка каталога должна читать фото так же, как CLI/API.

Отдельно проверяем палитровые PNG: старый код брал np.asarray(PIL.Image)
и для mode=P получал 2D-индексы палитры, которые preprocess принимал
за grayscale — цвета терялись ещё до энкодера.
"""

import importlib.util
from pathlib import Path

from PIL import Image as PILImage

ROOT = Path(__file__).resolve().parents[1]


def _build_embeddings():
    path = ROOT / "data_pipeline" / "build_embeddings.py"
    spec = importlib.util.spec_from_file_location("build_embeddings_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_embeddings_loads_palette_png_as_rgb(tmp_path):
    path = tmp_path / "palette.png"
    image = PILImage.new("P", (2, 2))
    image.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255] + [0, 0, 0] * 253)
    image.putdata([0, 1, 2, 0])
    image.save(path)

    loaded = _build_embeddings().load_image(path)

    assert loaded is not None
    assert loaded.shape == (2, 2, 3)
    assert tuple(loaded[0, 0]) == (255, 0, 0)
    assert tuple(loaded[0, 1]) == (0, 255, 0)


def test_build_embeddings_loads_exif_rotated_photo(tmp_path):
    path = tmp_path / "rotated.jpg"
    image = PILImage.new("RGB", (10, 20), color=(200, 10, 10))
    exif = PILImage.Exif()
    exif[0x0112] = 6
    image.save(path, exif=exif)

    loaded = _build_embeddings().load_image(path)

    assert loaded is not None
    assert loaded.shape == (10, 20, 3)
