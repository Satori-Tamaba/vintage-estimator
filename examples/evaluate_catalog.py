import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from vintage_estimator.classifier import classify
from vintage_estimator.encoder import EMBEDDING_DIM
from vintage_estimator.price_prediction import load_category_prices, predict_price
from vintage_estimator.retriever import retrieve
from vintage_estimator.retriever.catalog import load_catalog_files


def evaluate(catalog_dir):
    npz_path = catalog_dir / "embeddings.npz"
    csv_path = catalog_dir / "embeddings_metadata.csv"
    load_catalog_files(npz_path, csv_path, EMBEDDING_DIM)
    with np.load(npz_path, allow_pickle=False) as archive:
        embeddings = archive["embeddings"]
    metadata = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"lot_id": str})
    category_column = "canon_category" if "canon_category" in metadata else "category"
    categories = metadata.get(category_column, pd.Series(index=metadata.index, dtype="object"))
    image_urls = metadata.get("image_url", pd.Series(index=metadata.index, dtype="object"))
    labels = dict(zip(metadata["lot_id"], categories.fillna("")))
    results = []

    with TemporaryDirectory() as folder:
        fold_npz = Path(folder) / "embeddings.npz"
        fold_csv = Path(folder) / "embeddings_metadata.csv"
        for i, row in metadata.iterrows():
            keep = np.any(embeddings != embeddings[i], axis=1)
            if pd.notna(image_urls[i]):
                keep &= image_urls.ne(image_urls[i]).fillna(True).to_numpy(dtype=bool)
            if not keep.any():
                continue

            fold = metadata.loc[keep].copy()
            if category_column not in fold:
                fold[category_column] = ""
            fold.to_csv(fold_csv, index=False)
            np.savez(fold_npz, embeddings=embeddings[keep])
            load_catalog_files(fold_npz, fold_csv, EMBEDDING_DIM)
            load_category_prices(fold_csv)

            classification = classify(embeddings[i])
            neighbors = retrieve(embeddings[i], top_k=5)
            prices = [item.price for item in neighbors if item.price is not None]
            baseline = predict_price(classification, []).price
            category = labels[row["lot_id"]]
            results.append({
                "lot_id": row["lot_id"],
                "category": category,
                "predicted_category": classification.category,
                "actual": row["price"],
                "weighted": predict_price(classification, neighbors).price,
                "neighbor_median": median(prices) if prices else baseline,
                "category_median": baseline,
                "same_category_at_5": sum(
                    labels[item.item_id] == category for item in neighbors
                ) if category else None,
                "neighbor_ids": " ".join(item.item_id for item in neighbors),
            })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Сравнить оценки по каталогу без самоаналога")
    parser.add_argument("catalog_dir", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    if args.output_csv.exists():
        parser.error("выходной файл уже существует")

    results = evaluate(args.catalog_dir)
    if results.empty:
        parser.error("в каталоге нет лотов с независимыми аналогами")
    results.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    methods = ["weighted", "neighbor_median", "category_median"]
    priced = results.dropna(subset=["actual"])
    labeled = results[results["category"].ne("")]
    print(f"Лотов проверено: {len(results)}, с ценой: {len(priced)}, с категорией: {len(labeled)}")
    print(f"Совпадений с категорией: {labeled['category'].eq(labeled['predicted_category']).sum()}")
    print(f"Есть аналог той же категории в топ-5: {labeled['same_category_at_5'].gt(0).sum()}")
    shared = priced.dropna(subset=methods)
    for method in methods:
        available = priced.dropna(subset=[method])
        mae = (available[method] - available["actual"]).abs().mean()
        shared_mae = (shared[method] - shared["actual"]).abs().mean()
        print(f"{method}: оценок {len(available)}/{len(priced)}, MAE {mae:.0f} руб., "
              f"MAE на общей выборке ({len(shared)}): {shared_mae:.0f} руб.")


if __name__ == "__main__":
    main()
