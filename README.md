# Political affiliation detection — Archelec corpus

NLP project for detecting the political affiliation of French legislative candidates
from their *professions de foi* (election manifestos), covering five elections: 1973, 1978, 1981, 1988, 1993.

The full scientific report is in `report/report.pdf`.

## Data

Two sources are required and are not included in this repository. They are expected locally and should remain ignored by Git:

**OCR transcriptions** — cloned from `https://gitlab.teklia.com/ckermorvant/arkindex_archelec`.  
Place under `data/extracted/{year}/legislatives/` (one `.txt` file per page per candidate).

**Metadata** — CSV export from `https://archelec.sciencespo.fr/explorer`.  
Place at `data/raw/archelec_metadata.csv`.

## Repository structure

```
nlp-archelec/
├── arkindex_archelec/                # cloned Teklia repository, local/gitignored
├── data/
│   ├── raw/
│   │   └── archelec_metadata.csv     # local, gitignored
│   ├── extracted/                    # local, gitignored
│   │   ├── 1973/legislatives/
│   │   ├── 1978/legislatives/
│   │   ├── 1981/legislatives/
│   │   ├── 1988/legislatives/
│   │   └── 1993/legislatives/
│   └── processed/                    # generated, gitignored
│       └── dataset_clean.parquet
├── notebooks/
│   ├── 01_eda.ipynb                  # exploratory data analysis
│   ├── 03_baseline_tfidf.ipynb       # TF-IDF + logistic regression baseline
│   ├── 03b_leakage_analysis.ipynb    # data leakage audit
│   ├── 04_camembert.ipynb            # sentence-CamemBERT embeddings + classifier
│   ├── 05_confusion_analysis.ipynb   # confusion matrices and party proximity
│   ├── 06_umap_visualization.ipynb   # 2D UMAP projection and outlier detection
│   └── 07_temporal_analysis.ipynb    # cross-election temporal analysis
├── report/
│   └── report.pdf                    # NeurIPS-style scientific report
├── scripts/
│   └── build_dataset.py              # builds the joined dataset from raw sources
├── src/
│   ├── data_loader.py                # text loading, CSV ingestion, join logic
│   ├── preprocessing.py              # OCR cleaning, header and name removal
│   └── models.py                     # TF-IDF vectorizer, confusion matrix utilities
├── outputs/
│   ├── figures/                      # generated, kept in the repo for reference
│   ├── models/                       # generated, gitignored
│   └── embeddings/                   # generated, gitignored (CamemBERT, ~70 MB)
├── .python-version
└── pyproject.toml
```

## Setup

The project uses Python 3.11 managed with `uv`. `uv` can be installed from `https://docs.astral.sh/uv/`. Alternatively, dependencies can be installed with `pip` based on the contents of `pyproject.toml`.

```bash
uv sync
uv run python -m spacy download fr_core_news_md
```

## Usage

Build the dataset first:

```bash
uv run python scripts/build_dataset.py
```

Then run the notebooks in the order shown above: `01_eda`, `03_baseline_tfidf`, `03b_leakage_analysis`, `04_camembert`, `05_confusion_analysis`, `06_umap_visualization`, `07_temporal_analysis`.

Note: `04_camembert.ipynb` takes about 30 minutes on CPU due to the embedding extraction over the full corpus. Subsequent notebooks reuse the cached embeddings stored in `outputs/embeddings/`.

## Outputs

- `outputs/figures/` — figures used in the report (kept in the repo)
- `outputs/models/` — trained models and intermediate artifacts (generated, gitignored)
- `outputs/embeddings/` — cached CamemBERT embeddings, created by `04_camembert.ipynb` (generated, gitignored)
- `report/report.pdf` — final PDF report

## Dependencies

See `pyproject.toml`. Main packages: `scikit-learn`, `sentence-transformers`,
`spacy` (`fr_core_news_md`), `umap-learn`, `pandas`, `seaborn`.

The embedding model used is `dangvantuan/sentence-camembert-base` and is downloaded automatically by `sentence-transformers` on first use. An internet connection is therefore required the first time the embedding notebook is run.