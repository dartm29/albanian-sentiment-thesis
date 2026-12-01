# AlbAna Reproducibility Package

Files:

- `AlbAna_exclusions.csv`: the 342 excluded row IDs and their recorded reasons.
- `prepare_albana.py`: rebuilds the 10,400-row corpus used in the thesis.
- `create_albana_splits.py`: recreates the 80/10/10 split using the comment IDs.

To reproduce:

1. Rename/copy the original 10,742-row source file to `AlbAna_original.csv`.
2. Place it beside `AlbAna_exclusions.csv`.
3. Run `python prepare_albana.py`.
4. Run `python create_albana_splits.py`.

These commands write local CSV files beside the reconstruction scripts. The
generated files are ignored by Git and must not be committed.

The exclusions were decided by manual inspection before model evaluation. The
scripts apply those recorded decisions to the verified source file and recreate
the corpus and splits used in the thesis.
