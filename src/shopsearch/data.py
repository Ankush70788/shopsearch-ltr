"""Load the Wayfair WANDS product search dataset and build searchable text fields."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LABEL_GAIN = {"Exact": 2, "Partial": 1, "Irrelevant": 0}
FIELDS = ["name", "klass", "category", "features", "description"]


def _features_text(raw) -> str:
    """'color : caramel|woodspecies : acacia|legs : yes' -> 'caramel acacia'.

    Keeps categorical values only; drops yes/no flags and numeric dimensions, which add noise.
    """
    if not isinstance(raw, str):
        return ""
    out = []
    for part in raw.split("|"):
        if ":" not in part:
            continue
        _, val = part.split(":", 1)
        val = val.strip()
        if not val or val in ("yes", "no") or val.replace(".", "", 1).isdigit():
            continue
        out.append(val)
    return " ".join(out)


def load(data_dir: Path = DATA_DIR):
    products = pd.read_csv(data_dir / "product.csv", sep="\t")
    queries = pd.read_csv(data_dir / "query.csv", sep="\t")
    labels = pd.read_csv(data_dir / "label.csv", sep="\t")

    products = products.sort_values("product_id").reset_index(drop=True)
    assert (products.product_id.values == np.arange(len(products))).all()

    products["name"] = products.product_name.fillna("")
    products["klass"] = products.product_class.fillna("").str.replace("|", " ", regex=False)
    products["category"] = products["category hierarchy"].fillna("").str.replace("/", " ", regex=False)
    products["features"] = products.product_features.map(_features_text)
    products["description"] = products.product_description.fillna("")
    for col in ["rating_count", "average_rating", "review_count"]:
        products[col] = products[col].fillna(0.0)

    labels["gain"] = labels.label.map(LABEL_GAIN).astype(np.int8)
    qrels = {
        int(qid): dict(zip(g.product_id.astype(int), g.gain.astype(int)))
        for qid, g in labels.groupby("query_id")
    }
    queries = queries[queries.query_id.isin(qrels)].reset_index(drop=True)
    return products, queries, qrels
