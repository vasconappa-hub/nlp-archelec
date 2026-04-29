import re

import pandas as pd
from tqdm import tqdm


def _ascii_key(s: str) -> str:
    """Réduit une chaîne à ses caractères ASCII bas (insensible à la casse).

    Permet de comparer des valeurs dont l'encodage des accents est incohérent.
    """
    return "".join(c for c in s if ord(c) < 128).lower()


_NON_MENTIONNE_KEY = _ascii_key("non mentionné")  # "non mentionn"
_HEADER_SCAN_LINES = 20

_PARTY_MAPPING: dict[str, str] = {
    # extreme_gauche
    "Lutte ouvrière": "extreme_gauche",
    "Ligue communiste révolutionnaire": "extreme_gauche",
    "Ligue communiste": "extreme_gauche",
    "Parti socialiste unifié": "extreme_gauche",
    # communistes
    "Parti communiste français": "communistes",
    "Parti communiste français;Parti socialiste;Mouvement des radicaux de gauche": "communistes",
    # gauche
    "Parti socialiste": "gauche",
    "Parti socialiste;Mouvement des radicaux de gauche": "gauche",
    "Mouvement des radicaux de gauche": "gauche",
    "Parti socialiste;Radicaux de gauche": "gauche",
    # centre
    "Union pour la démocratie française": "centre",
    "Mouvement réformateur": "centre",
    "Mouvement des démocrates": "centre",
    # droite
    "Rassemblement pour la République": "droite",
    "Rassemblement pour la République;Union pour la démocratie française": "droite",
    "Union pour la démocratie française;Rassemblement pour la République": "droite",
    "Union des républicains de progrès": "droite",
    "Alliance républicaine indépendante et libérale": "droite",
    "Union des républicains de progrès;Union des démocrates pour la République;Républicains indépendants;Centre Démocratie et Progrès": "droite",
    "Union des républicains de progrès;Républicains indépendants": "droite",
    # extreme_droite
    "Front national": "extreme_droite",
    "Front national;Centre démocrate et républicain": "extreme_droite",
    "Parti des forces nouvelles": "extreme_droite",
    # ecologistes
    "Nouveaux écologistes du rassemblement nature et animaux": "ecologistes",
    "Verts;Génération écologie": "ecologistes",
    "Génération écologie;Verts": "ecologistes",
    "Nouveaux écologistes du rassemblement nature et animaux;Union nationale écologiste;Parti pour la défense des animaux;Mouvement universaliste": "ecologistes",
    "Ecologie les Verts;Génération écologie": "ecologistes",
    # divers (explicites)
    "indépendant": "divers",
    "Parti de la loi naturelle": "divers",
    "Parti ouvrier européen": "divers",
}

# Patterns d'en-têtes institutionnels à supprimer sur tout le texte
_HEADER_RE = re.compile(
    r"sciences?\s+po|cevipof"
    r"|r[eé]publique\s+fran[cç]aise?"
    r"|libert[eé]\s*[-–]\s*[eé]galit[eé]"
    r"|[eé]galit[eé]\s*[-–]\s*fraternit[eé]"
    r"|[eé]lections?\s+l[eé]gislatives?"
    r"|assembl[eé]e\s+nationale",
    re.IGNORECASE,
)

# Patterns de noms de partis : appliqués uniquement aux _HEADER_SCAN_LINES premières lignes
_PARTY_HEADER_RE = re.compile(
    r"parti\s+communiste"
    r"|parti\s+socialiste"
    r"|front\s+national"
    r"|les\s+fran[cç]ais\s+d.abord"
    r"|jean.?marie"
    r"|lutte\s+ouvri[eè]re"
    r"|rassemblement\s+pour\s+la\s+r[eé]publique"
    r"|union\s+pour\s+la\s+d[eé]mocratie"
    r"|parti\s+socialiste\s+unifi[eé]"
    r"|nouveaux\s+[eé]cologistes"
    r"|union\s+des\s+r[eé]publicains"
    r"|g[eé]n[eé]ration\s+[eé]cologie"
    r"|ligue\s+communiste"
    r"|mouvement\s+r[eé]formateur"
    r"|mouvement\s+des\s+radicaux"
    r"|mouvement\s+des\s+d[eé]mocrates"
    r"|parti\s+des\s+forces\s+nouvelles"
    r"|alliance\s+r[eé]publicaine"
    r"|centre\s+national\s+des\s+ind[eé]pendants"
    r"|r[eé]publicains\s+ind[eé]pendants"
    r"|france\s+unie"
    r"|entente\s+des\s+[eé]cologistes"
    r"|les\s+verts\b"
    r"|parti\s+ouvrier\s+europ[eé]en"
    r"|parti\s+de\s+la\s+loi\s+naturelle"
    r"|centre\s+progr[eè]s"
    r"|centre\s+d[eé]mocratie",
    re.IGNORECASE,
)

_SPACES_RE = re.compile(r"\s+")
_FFFD_RE = re.compile("�+")


# Lookup normalisé ASCII pour tolérer les incohérences d'encodage du CSV source
_PARTY_MAPPING_ASCII: dict[str, str] = {
    _ascii_key(k): v for k, v in _PARTY_MAPPING.items()
}


def map_party(soutien: str) -> str | None:
    """Mappe une valeur brute de titulaire-soutien vers une famille politique.

    Retourne None pour 'non mentionné', 'divers' pour les valeurs non listées.
    La comparaison est normalisée en ASCII pour tolérer les incohérences d'encodage.
    """
    if not soutien:
        return None
    key = _ascii_key(soutien)
    if key == _NON_MENTIONNE_KEY:
        return None
    return _PARTY_MAPPING_ASCII.get(key, "divers")


def clean_text(text: str, candidate_name: str | None = None) -> str:
    """Nettoie un texte de profession de foi.

    Supprime en-têtes institutionnels et lignes de parti (sur les
    _HEADER_SCAN_LINES premières lignes), retire le nom du candidat si fourni.
    """
    text = _FFFD_RE.sub(" ", text)

    cleaned = []
    for i, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if _HEADER_RE.search(stripped):
            continue
        if i < _HEADER_SCAN_LINES and _PARTY_HEADER_RE.search(stripped):
            continue
        cleaned.append(stripped)

    result = " ".join(cleaned)

    if candidate_name:
        for part in candidate_name.split():
            if len(part) > 2:
                result = re.sub(re.escape(part), " ", result, flags=re.IGNORECASE)

    return _SPACES_RE.sub(" ", result).strip()


def prepare_dataset(df: pd.DataFrame, drop_divers: bool = True) -> pd.DataFrame:
    """Pipeline complet de préprocessing sur le DataFrame de load_dataset().

    Ajoute 'family' et 'text_clean', filtre les docs sans famille et < 50 mots.
    """
    out = df.copy()

    out["family"] = out["titulaire-soutien"].apply(map_party)
    out = out[out["family"].notna()].copy()

    if drop_divers:
        out = out[out["family"] != "divers"].copy()

    out["candidate_name"] = (
        out["titulaire-prenom"].fillna("") + " " + out["titulaire-nom"].fillna("")
    ).str.strip().replace("", None)

    records = [
        clean_text(row.text, row.candidate_name)
        for row in tqdm(out.itertuples(), total=len(out), desc="nettoyage", unit="doc")
    ]
    out["text_clean"] = records

    n_words = out["text_clean"].str.split().str.len()
    out = out[n_words >= 50].copy()

    cols = [
        "id", "year", "text", "text_clean", "family", "candidate_name",
        "titulaire-sexe", "titulaire-profession", "departement", "departement-nom",
    ]
    return out[cols].reset_index(drop=True)
