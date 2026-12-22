"""Collecte, nettoyage et contrôles des tirs Understat (archive publique)."""

import hashlib
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parent.parent
ADVERSE = {"h": "a", "a": "h"}


def charger_config():
    """Lit config.yaml."""
    return yaml.safe_load((RACINE / "config.yaml").read_text(encoding="utf-8"))


def telecharger(source):
    """Télécharge les fichiers absents et vérifie leur empreinte ; renvoie leurs chemins."""
    dossier = RACINE / source["dossier"]
    dossier.mkdir(parents=True, exist_ok=True)
    chemins = []
    for nom, empreinte in source["fichiers"].items():
        chemin = dossier / nom
        if not chemin.exists():
            urllib.request.urlretrieve(source["url"] + nom, chemin)
        if hashlib.sha256(chemin.read_bytes()).hexdigest() != empreinte:
            raise ValueError(f"{nom} a changé depuis la vérification")
        chemins.append(chemin)
    return chemins


def lire_rds(chemin):
    """Lit un fichier .rds et le garde en parquet pour les lectures suivantes."""
    cache = Path(chemin).with_suffix(".parquet")
    if not cache.exists():
        import rdata

        table = pd.DataFrame(rdata.read_rds(chemin, default_encoding="utf-8"))
        table.to_parquet(cache, index=False)
    return pd.read_parquet(cache)


def lire_archive(chemins):
    """Lit les cinq championnats en parallèle et les empile."""
    with ProcessPoolExecutor(max_workers=len(chemins)) as pool:
        return pd.concat(pool.map(lire_rds, chemins), ignore_index=True)


def nettoyer(brut):
    """Harmonise les noms et les types, sans retirer aucune ligne."""
    entiers = {"id": "tir_id", "match_id": "match_id", "season": "saison", "minute": "minute",
               "home_goals": "buts_dom", "away_goals": "buts_ext"}
    tirs = brut[list(entiers)].astype("int64").rename(columns=entiers)
    tirs["championnat"] = brut["league"].astype(str).str.replace("_", " ")
    tirs["date"] = pd.to_datetime(brut["date"])
    tirs["dom"], tirs["ext"] = brut["home_team"].astype(str), brut["away_team"].astype(str)
    tirs["camp"] = brut["home_away"].fillna(brut["h_a"]).astype(str)
    tirs["joueur"], tirs["situation"] = brut["player"].astype(str), brut["situation"].astype(str)
    tirs["resultat"], tirs["xg"] = brut["result"].astype(str), brut["xG"].astype(float)
    csc = tirs["resultat"] == "OwnGoal"
    tirs["est_tir"], tirs["penalty"] = ~csc, tirs["situation"] == "Penalty"
    tirs["but"] = csc | (tirs["resultat"] == "Goal")
    # Un but contre son camp est noté du côté du joueur fautif : il profite à l'adversaire.
    tirs["camp_but"] = tirs["camp"].where(~csc, tirs["camp"].map(ADVERSE)).where(tirs["but"])
    return tirs.sort_values(["match_id", "tir_id"], ignore_index=True)


def ajouter_mi_temps(tirs, zone):
    """Déduit la mi-temps de l'ordre des identifiants ; `mi_temps_sure` dit si c'est certain."""
    tirs = tirs.sort_values(["match_id", "tir_id"], ignore_index=True)
    recul = tirs.groupby("match_id")["minute"].diff() < 0
    apres = recul.groupby(tirs["match_id"]).cumsum() > 0
    connu = recul.groupby(tirs["match_id"]).transform("any")
    premiere = (tirs["minute"] < 45) | (connu & ~apres)
    tirs["mi_temps"] = np.where(premiere, 1, 2)
    tirs["mi_temps_sure"] = connu | ~tirs["minute"].between(*zone)
    return tirs


def table_matchs(tirs):
    """Une ligne par match : équipes, score officiel, score reconstruit et nombre de tirs."""
    infos = ["championnat", "saison", "date", "dom", "ext", "buts_dom", "buts_ext"]
    par_match = tirs.groupby("match_id")
    matchs = par_match[infos].first()
    for camp, nom in (("h", "dom"), ("a", "ext")):
        matchs[f"recon_{nom}"] = (tirs["camp_but"] == camp).groupby(tirs["match_id"]).sum()
        matchs[f"tirs_{nom}"] = (tirs["est_tir"] & (tirs["camp"] == camp)).groupby(tirs["match_id"]).sum()
    matchs["dernier_tir"] = par_match["minute"].max()
    return matchs.reset_index()


def ecarts_score(matchs):
    """Matchs dont le score reconstruit diffère du score officiel."""
    faux = (matchs["buts_dom"] != matchs["recon_dom"]) | (matchs["buts_ext"] != matchs["recon_ext"])
    return matchs[faux]


def matchs_sans_xg(tirs):
    """Identifiants des matchs dont tous les tirs ont un xG nul."""
    maxi = tirs[tirs["est_tir"]].groupby("match_id")["xg"].max()
    return maxi.index[maxi == 0].tolist()


def matchs_par_club(matchs):
    """Nombre de matchs joués par chaque club, par championnat et par saison."""
    cote = [matchs[["championnat", "saison", c]].rename(columns={c: "club"}) for c in ("dom", "ext")]
    return pd.concat(cote).groupby(["championnat", "saison", "club"]).size().rename("matchs").reset_index()


def calibration(tirs, par):
    """Buts, xG et ratio buts/xG des tirs hors penalty, avec un intervalle à 95 % approché."""
    t = tirs[tirs["est_tir"] & ~tirs["penalty"]]
    t = t.assign(var=t["xg"] * (1 - t["xg"]))
    r = t.groupby(par, observed=True).agg(tirs=("xg", "size"), xg=("xg", "sum"), buts=("but", "sum"), var=("var", "sum"))
    r["ratio"] = r["buts"] / r["xg"]
    marge = 1.96 * np.sqrt(r.pop("var")) / r["xg"]
    return r.assign(bas=r["ratio"] - marge, haut=r["ratio"] + marge)
