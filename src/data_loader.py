from pathlib import Path

import pandas as pd
from tqdm import tqdm

YEARS = [1973, 1978, 1981, 1988, 1993]

DATA_ROOT = Path(__file__).parent.parent / "data"

_META_COLS = [
    "id",
    "date",
    "contexte-election",
    "contexte-tour",
    "departement",
    "departement-nom",
    "departement-insee",
    "titulaire-nom",
    "titulaire-prenom",
    "titulaire-sexe",
    "titulaire-age",
    "titulaire-profession",
    "titulaire-soutien",
    "titulaire-liste",
    "suppleant-nom",
    "suppleant-prenom",
]


def _txt_dir(year: int) -> Path:
    base = DATA_ROOT / "extracted" / str(year)
    for candidate in (
        base / "legislatives",
        base / "text_files" / str(year) / "legislatives",
    ):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Répertoire textes introuvable pour {year}")


def load_texts(years: list[int] = YEARS) -> pd.DataFrame:
    """Charge les professions de foi (_PF_) pour les années demandées.

    Retourne un DataFrame avec colonnes : id, year, text.
    Les fichiers _BV_ (bulletins de vote) sont exclus.
    """
    paths: list[tuple[Path, int]] = []
    for year in years:
        d = _txt_dir(year)
        paths.extend((p, year) for p in sorted(d.glob("*_PF_*.txt")))

    records = []
    for path, year in tqdm(paths, desc="lecture txt", unit="fichier"):
        records.append({
            "id": path.stem,
            "year": year,
            "text": path.read_text(encoding="utf-8"),
        })
    return pd.DataFrame(records)


def load_metadata(years: list[int] = YEARS) -> pd.DataFrame:
    """Charge et filtre les métadonnées CSV pour les années demandées.

    Retourne un DataFrame avec les colonnes utiles à la classification.
    """
    df = pd.read_csv(
        DATA_ROOT / "raw" / "archelec_metadata.csv",
        usecols=_META_COLS,
        dtype=str,
        encoding="utf-8",
        encoding_errors="replace",
    )
    df["year"] = df["id"].str.extract(r"_L_(\d{4})_", expand=False).astype("Int64")
    return df[df["year"].isin(years)].reset_index(drop=True)


def load_dataset(years: list[int] = YEARS) -> pd.DataFrame:
    """Charge et joint textes et métadonnées sur la colonne 'id'.

    Retourne un DataFrame (inner join) prêt pour l'analyse.
    """
    texts = load_texts(years)
    meta = load_metadata(years)
    df = texts.merge(meta, on="id", how="inner", suffixes=("", "_meta"))
    if "year_meta" in df.columns:
        df = df.drop(columns=["year_meta"])
    return df.reset_index(drop=True)
