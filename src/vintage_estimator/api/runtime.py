"""Общая инициализация каталога для HTTP и CLI."""

from pathlib import Path

from vintage_estimator.classifier import load_style_reference_files
from vintage_estimator.encoder import EMBEDDING_DIM
from vintage_estimator.price_prediction import load_category_prices
from vintage_estimator.retriever.catalog import load_catalog_files

STYLE_NPZ = "style_reference.npz"
STYLE_METADATA = "style_reference_metadata.csv"


def initialize_catalog(data_dir: str | Path) -> None:
    """Подключает готовые артефакты; отсутствие каталога — ошибка запуска.

    Reference стилей опционален: без него пайплайн работает, а style
    остаётся None. Если же один из двух файлов на месте, второй тоже
    обязателен — иначе это признак битой сборки.
    """
    directory = Path(data_dir)
    metadata_path = directory / "embeddings_metadata.csv"
    load_catalog_files(directory / "embeddings.npz", metadata_path, EMBEDDING_DIM)
    load_category_prices(str(metadata_path))

    style_npz = directory / STYLE_NPZ
    style_metadata = directory / STYLE_METADATA
    if style_npz.exists() and style_metadata.exists():
        load_style_reference_files(style_npz, style_metadata)
    elif style_npz.exists() or style_metadata.exists():
        missing = style_metadata if style_npz.exists() else style_npz
        raise ValueError(f"не хватает файла reference стилей: {missing}")
