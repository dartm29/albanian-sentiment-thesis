# Experiment notebooks

This folder contains 12 code-only notebooks for the three research questions.
The copies contain no saved outputs.

Several original runs have incomplete records of package versions or model
revisions. The AlbAna in-domain Qwen notebook and the EduSenti-to-AlbAna rerun
notebook record their checkpoint revision and software environment. The rerun
produced a different validation score from the original run.

The scripts in `analysis/` recalculate the reported results from separately
stored predictions, validation scores, and the fixed dataset partitions.
The exploratory Gemma, EuroLLM, and Apertus notebooks are kept separately.

Install `requirements-notebooks.txt` for the shared dependencies. The Qwen
notebooks also require a CUDA-capable GPU and `bitsandbytes`. The cross-domain
Qwen notebook additionally imports `flash-attn`.
