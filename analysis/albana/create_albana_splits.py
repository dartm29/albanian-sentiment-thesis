#!/usr/bin/env python3
"""
Create the frozen deterministic, label-blind 80/10/10 AlbAna split.

The split key depends ONLY on:
  - fixed seed
  - comment id

It does not use labels, annotation agreement, agreement counts, or original
row order.
"""

import hashlib
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("AlbAna_model_ready_10400.csv")
SEED = "AlbAna-label-blind-split-v1-2026"

TRAIN_FILE = Path("AlbAna_train_80.csv")
VALIDATION_FILE = Path("AlbAna_validation_10.csv")
TEST_FILE = Path("AlbAna_test_10.csv")

def split_key(row_id):
    payload = f"{SEED}:{int(row_id)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def main():
    df = pd.read_csv(INPUT_FILE)
    assert len(df) == 10400
    assert df["id"].is_unique

    work = df.copy()
    work["_split_key"] = work["id"].map(split_key)

    # SHA-256 hexadecimal strings have fixed length, so lexical ordering is
    # equivalent to ordering their underlying 256-bit integer values.
    work = work.sort_values("_split_key", kind="mergesort").reset_index(drop=True)

    train = work.iloc[:8320].drop(columns="_split_key")
    validation = work.iloc[8320:9360].drop(columns="_split_key")
    test = work.iloc[9360:].drop(columns="_split_key")

    assert len(train) == 8320
    assert len(validation) == 1040
    assert len(test) == 1040

    train_ids = set(train["id"])
    validation_ids = set(validation["id"])
    test_ids = set(test["id"])

    assert not (train_ids & validation_ids)
    assert not (train_ids & test_ids)
    assert not (validation_ids & test_ids)
    assert len(train_ids | validation_ids | test_ids) == 10400

    # Exact-text leakage check after the frozen normalization.
    assert not (set(train["text"]) & set(validation["text"]))
    assert not (set(train["text"]) & set(test["text"]))
    assert not (set(validation["text"]) & set(test["text"]))

    train.to_csv(TRAIN_FILE, index=False)
    validation.to_csv(VALIDATION_FILE, index=False)
    test.to_csv(TEST_FILE, index=False)

    print("Created deterministic label-blind split:")
    print(f"  train:      {len(train):,}")
    print(f"  validation: {len(validation):,}")
    print(f"  test:       {len(test):,}")

if __name__ == "__main__":
    main()
