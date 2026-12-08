"""Собирает reference-эмбеддинги размеченных по стилю фото для kNN.

Зачем: classifier.style предсказывает стиль голосованием ближайших
размеченных изображений. Reference — отдельный артефакт, чтобы не менять
каталог retriever и price prediction.

Запуск:
    uv run python data_pipeline/build_style_reference.py
    uv run python data_pipeline/build_style_reference.py --csv data/monetnik_kitchen.csv

Результат:
    data/style_reference.npz          — матрица N x 512
    data/style_reference_metadata.csv — lot_id, canon_style, canon_group, title, image_url

Скрипт каждый раз пересобирает reference целиком: размеченных фото
меньше тысячи, а инкрементальная досборка усложнила бы проверку
согласованности матрицы и CSV.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_embeddings import image_path, lot_id_from_url  # noqa: E402
from vintage_estimator.classifier.styles import (  # noqa: E402
    canonical_style,
    canonical_style_group,
)
from vintage_estimator.encoder import EMBEDDING_DIM, encode_batch  # noqa: E402
from vintage_estimator.preprocessing import load_image, preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REFERENCE_NPZ = DATA_DIR / "style_reference.npz"
REFERENCE_CSV = DATA_DIR / "style_reference_metadata.csv"

log = logging.getLogger("build_style_reference")


def load_rows(csv_paths: list[Path]) -> pd.DataFrame:
    """Размеченные художественным стилем строки без дублей по lot_id."""
    frames = [pd.read_csv(path, encoding="utf-8-sig") for path in csv_paths]
    rows = pd.concat(frames, ignore_index=True)
    rows["lot_id"] = rows["url"].map(lot_id_from_url)
    rows = rows[rows["lot_id"] != ""]
    rows = rows.drop_duplicates(subset="lot_id", keep="first")
    rows["canon_style"] = rows["style"].map(canonical_style)
    rows["canon_group"] = rows["style"].map(canonical_style_group)
    rows = rows[rows["canon_style"].notna()].reset_index(drop=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", nargs="*", type=Path,
        help="CSV-файлы Монетника (по умолчанию: все data/monetnik_*.csv)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-npz", type=Path, default=REFERENCE_NPZ)
    parser.add_argument("--out-csv", type=Path, default=REFERENCE_CSV)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    csv_paths = args.csv or sorted(DATA_DIR.glob("monetnik_*.csv"))
    if not csv_paths:
        raise SystemExit(f"нет CSV-файлов в {DATA_DIR} — сначала запустите data_pipeline/parse.py")

    rows = load_rows(csv_paths)
    log.info("Размеченных по стилю лотов: %d", len(rows))
    log.info("Распределение стилей:\n%s", rows["canon_style"].value_counts().to_string())
    if rows.empty:
        raise SystemExit("в CSV нет ни одной распознанной метки стиля")

    embeddings: list[np.ndarray] = []
    metadata: list[dict] = []
    missing = 0
    for start in range(0, len(rows), args.batch_size):
        chunk = rows.iloc[start : start + args.batch_size]
        images = []
        valid_rows = []
        for _, row in chunk.iterrows():
            path = image_path(str(row["lot_id"]))
            if path is None:
                missing += 1
                continue
            try:
                images.append(preprocess(load_image(path)))
            except Exception as exc:  # noqa: BLE001 — битое фото не должно ронять сборку
                log.warning("%s: не читается (%s)", path.name, exc)
                missing += 1
                continue
            valid_rows.append(row)

        if not images:
            continue

        encoded = encode_batch(images)
        for row, embedding in zip(valid_rows, encoded):
            embeddings.append(embedding)
            metadata.append(
                {
                    "lot_id": str(row["lot_id"]),
                    "canon_style": row["canon_style"],
                    "canon_group": row["canon_group"],
                    "title": row.get("title"),
                    "image_url": row.get("image_url"),
                }
            )
        log.info("Посчитано %d/%d", len(metadata), len(rows))

    if not embeddings:
        raise SystemExit("не удалось посчитать ни одного эмбеддинга стиля")

    matrix = np.stack(embeddings).astype(np.float32)
    if matrix.shape[1] != EMBEDDING_DIM:
        raise SystemExit(f"неожиданная размерность эмбеддинга: {matrix.shape[1]}")

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, embeddings=matrix)
    pd.DataFrame(metadata).to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    log.info(
        "Готово: %d векторов dim=%d, пропущено фото: %d -> %s + %s",
        len(metadata), EMBEDDING_DIM, missing, args.out_npz, args.out_csv,
    )


if __name__ == "__main__":
    main()
