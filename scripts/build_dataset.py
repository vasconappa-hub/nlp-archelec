"""Construit data/processed/dataset_clean.parquet à partir des sources brutes."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader import load_dataset
from preprocessing import prepare_dataset

OUTPUT = Path(__file__).parent.parent / "data" / "processed" / "dataset_clean.parquet"


def main() -> None:
    df_raw = load_dataset()
    df = prepare_dataset(df_raw, drop_divers=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT, index=False)
    print(f"{len(df)} documents écrits dans {OUTPUT}")


if __name__ == "__main__":
    main()
