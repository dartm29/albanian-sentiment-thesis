# Sentiment Analysis for Low-Resource Languages: a Case Study on Albanian

This repository contains the LaTeX source, analysis and reconstruction scripts,
and experiment notebooks for Dart Musta’s bachelor’s thesis at the Technical
University of Munich. The notebooks are code-only copies without outputs.
The datasets, prediction files, and model checkpoints are stored separately.

## Python environment

Python 3.12 is recommended, and Python 3.9 or newer is supported. Create an
isolated environment before running the analysis scripts:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install `requirements-notebooks.txt` to run the experiment notebooks. The Qwen
notebooks also require GPU-specific dependencies.

## Local workflow

Install a TeX distribution that provides `latexmk`, `pdflatex`, and `bibtex`.
Run `make pdf` from the repository root, then open `build/main.pdf`.

Regenerating the evaluation outputs requires the retained source data,
prediction files, and validation scores. With those inputs available, set
`THESIS_LIBRARY_ROOT` to the source materials directory and run:

```sh
export THESIS_LIBRARY_ROOT=/absolute/path/to/research-library
make evidence PYTHON=.venv/bin/python
```

The AlbAna reconstruction package is stored in `analysis/albana/`. It requires
the user-supplied original source file and writes local CSV files beside the
reconstruction scripts. These files are ignored by Git and must not be
committed. See `analysis/albana/README.md` for the preparation and partitioning
instructions.

## Template attribution

This repository uses the [TUM-Dev LaTeX thesis
template](https://github.com/TUM-Dev/tum-thesis-latex), created by Florian
Walch and contributors. The template files remain subject to the [Creative
Commons Attribution-ShareAlike 4.0 International
licence](https://creativecommons.org/licenses/by-sa/4.0/). This licence applies
only to the template files, not to the thesis text, original analysis code,
datasets, code-only notebooks, or resulting PDF. Further licensing and release
boundaries are documented in [LICENSES.md](LICENSES.md).
