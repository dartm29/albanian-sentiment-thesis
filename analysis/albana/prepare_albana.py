#!/usr/bin/env python3
"""
Reproduce the model-ready 10,400-row AlbAna corpus used in the thesis.

Historical note:
The original quality-control decisions were made through manual dataset
inspection. This script does not claim to recreate the historical decision
process. Instead, it deterministically reproduces the exact experimental
corpus from:
  1) the original 10,742-row AlbAna release, and
  2) the frozen exclusion-ID audit file.

Text normalization reproduces the already-used model-ready file exactly.
"""

import pandas as pd
import re
import unicodedata
from pathlib import Path

RAW_FILE = Path("AlbAna_original.csv")
EXCLUSION_FILE = Path("AlbAna_exclusions.csv")
OUTPUT_FILE = Path("AlbAna_model_ready_10400.csv")

def normalize_text(value):
    """Minimal normalization used in the frozen model-ready corpus."""
    text = "" if pd.isna(value) else str(value)

    # Unicode compatibility normalization:
    # e.g. typographic ellipsis -> "...", double exclamation -> "!!",
    # full-width punctuation -> ASCII equivalents where applicable.
    text = unicodedata.normalize("NFKC", text)

    # Remove zero-width joiner/non-joiner characters while retaining
    # the visible emoji/symbol code points.
    text = text.replace("\u200d", "").replace("\u200c", "")

    # Preserve the existence of an embedded URL without exposing the URL.
    text = re.sub(r"(https?://\S+|www\.\S+)", r" <URL> ", text)

    # Collapse repeated whitespace and trim boundaries.
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    raw = pd.read_csv(RAW_FILE)
    excluded = pd.read_csv(EXCLUSION_FILE)

    raw["Id"] = raw["Id"].astype(int)
    excluded["id"] = excluded["id"].astype(int)

    # Remove exactly the manually curated exclusion IDs.
    df = raw.loc[~raw["Id"].isin(set(excluded["id"]))].copy()

    # Derive model-ready fields.
    df["id"] = df["Id"]
    df["text"] = df["Comment"].map(normalize_text)
    df["label"] = df["Final annotation"].astype(int)

    annot_cols = ["Annot 1", "Annot 2", "Annot 3"]
    df["agreement_count"] = (
        df[annot_cols].eq(df["Final annotation"], axis=0).sum(axis=1).astype(int)
    )
    df["annotation_agreement"] = df["agreement_count"].map(
        {3: "unanimous", 2: "majority"}
    )

    out = df[
        ["id", "text", "label", "annotation_agreement", "agreement_count"]
    ].copy()

    assert len(raw) == 10742
    assert len(excluded) == 342
    assert len(out) == 10400
    assert out["id"].is_unique
    assert set(out["agreement_count"].unique()).issubset({2, 3})
    assert not out["text"].isna().any()

    out.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {OUTPUT_FILE} with {len(out):,} rows.")

if __name__ == "__main__":
    main()
