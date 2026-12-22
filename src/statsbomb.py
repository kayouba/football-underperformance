"""Collecte StatsBomb en flux : on ne garde que les tirs, buts, fins de période, cartons rouges et engagements."""

import gzip
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.donnees import ADVERSE, RACINE

ROUGES = ("Red Card", "Second Yellow")


def lire_url(url, essais=4):
    """Lit un fichier JSON distant, en réessayant si le réseau coupe."""
    for k in range(essais):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        except OSError:
            if k == essais - 1:
                raise


def reduire(evenements):
    """Garde seulement les événements utiles, avec leurs champs utiles."""
    garde = []
    for e in evenements:
        genre, tir = e["type"]["name"], e.get("shot", {})
        carton = (e.get("foul_committed") or e.get("bad_behaviour") or {}).get("card", {}).get("name")
        engagement = e.get("pass", {}).get("type", {}).get("name") == "Kick Off"
        if genre in ("Shot", "Own Goal For", "Half End") or carton in ROUGES or engagement:
            nom = "Rouge" if carton in ROUGES else "Engagement" if engagement else genre
            garde.append({"ordre": e["index"], "periode": e["period"], "temps": e["timestamp"], "minute": e["minute"], "seconde": e["second"],
                          "genre": nom, "equipe": e["team"]["name"], "xg": tir.get("statsbomb_xg"),
                          "but": tir.get("outcome", {}).get("name") == "Goal", "penalty": tir.get("type", {}).get("name") == "Penalty"})
    return garde


def collecter(cfg, processus=12):
    """Télécharge les matchs absents (reprise possible) et renvoie la table des matchs et celle des événements."""
    dossier = RACINE / cfg["dossier"]
    dossier.mkdir(parents=True, exist_ok=True)
    matchs = []
    for groupe in ("championnats", "tournois"):
        for nom, (c, s) in cfg[groupe].items():
            liste = dossier / f"liste_{c}_{s}.json"
            if not liste.exists():
                liste.write_text(json.dumps(lire_url(f"{cfg['url']}matches/{c}/{s}.json")))
            matchs += [{**m, "groupe": groupe, "nom": nom} for m in json.loads(liste.read_text())]

    def un_match(i):
        chemin = dossier / f"{i}.json"
        if not chemin.exists():
            contenu = json.dumps(reduire(lire_url(f"{cfg['url']}events/{i}.json")))
            provisoire = chemin.with_suffix(".tmp")
            provisoire.write_text(contenu)
            provisoire.rename(chemin)
        return [{"match_id": i, **e} for e in json.loads(chemin.read_text())]

    with ThreadPoolExecutor(processus) as pool:
        evenements = [e for lot in pool.map(un_match, [m["match_id"] for m in matchs]) for e in lot]
    return _table_matchs(matchs), pd.DataFrame(evenements).sort_values(["match_id", "periode", "temps", "ordre"], ignore_index=True)


def _table_matchs(matchs):
    """Une ligne par match, avec les mêmes noms de colonnes que pour Understat."""
    return pd.DataFrame([{"match_id": m["match_id"], "groupe": m["groupe"], "championnat": m["nom"], "saison": 2015 if m["groupe"] == "championnats" else 0,
                          "date": m["match_date"], "dom": m["home_team"]["home_team_name"], "ext": m["away_team"]["away_team_name"],
                          "buts_dom": m["home_score"], "buts_ext": m["away_score"]} for m in matchs]).sort_values("match_id", ignore_index=True)


def en_tirs(evenements, matchs):
    """Met les tirs et les buts contre son camp au format Understat, sans les tirs au but (période 5)."""
    t = evenements[evenements["genre"].isin(["Shot", "Own Goal For"]) & (evenements["periode"] < 5)]
    t = t.merge(matchs[["match_id", "championnat", "saison", "dom"]], on="match_id")
    csc = t["genre"] == "Own Goal For"
    profite = pd.Series(np.where(t["equipe"] == t["dom"], "h", "a"), t.index)
    t = t.assign(camp=profite.where(~csc, profite.map(ADVERSE)), but=t["but"].astype(bool) | csc, est_tir=~csc,
                 penalty=t["penalty"].astype(bool), xg=t["xg"].astype(float).fillna(0.0), mi_temps=t["periode"])
    return t.assign(camp_but=profite.where(t["but"]), tir_id=np.arange(len(t)))


def origine_tirs(cfg, matchs, processus=12):
    """Relit les matchs de championnat (en version compressée) pour savoir quels tirs viennent d'un contre."""
    chemin = RACINE / cfg["contres"]
    if not chemin.exists():
        def un_match(i):
            demande = urllib.request.Request(f"{cfg['url']}events/{i}.json", headers={"Accept-Encoding": "gzip"})
            with urllib.request.urlopen(demande, timeout=60) as r:
                corps = r.read()
                evenements = json.loads(gzip.decompress(corps) if r.headers.get("Content-Encoding") == "gzip" else corps)
            return [{"match_id": i, "ordre": e["index"], "contre": e["play_pattern"]["name"] == "From Counter"} for e in evenements if e["type"]["name"] == "Shot"]

        with ThreadPoolExecutor(processus) as pool:
            lignes = [x for lot in pool.map(un_match, matchs["match_id"].tolist()) for x in lot]
        pd.DataFrame(lignes).to_parquet(chemin, index=False)
    return pd.read_parquet(chemin)


def raconter_match(evenements, ouverture):
    """Un match célèbre : xG cumulés de chaque équipe, buts, et bilan juste avant le premier but."""
    e = evenements[(evenements["match_id"] == ouverture["match_id"]) & (evenements["genre"] == "Shot") & (evenements["periode"] <= 2)]
    e = e.sort_values(["periode", "temps", "ordre"]).reset_index(drop=True)
    t = np.where(e["periode"] == 1, np.minimum(e["minute"] + e["seconde"] / 60, 45), e["minute"] + e["seconde"] / 60)
    premier, r = int(e.index[e["but"].astype(bool)][0]), {"favori": {}, "adversaire": {}}
    for nom, ici in (("favori", e["equipe"] == ouverture["favori"]), ("adversaire", e["equipe"] != ouverture["favori"])):
        cumul = e["xg"].astype(float).where(ici, 0).cumsum()
        r[nom] = {"tirs": int(ici.sum()), "xg": float(cumul.iloc[-1]), "tirs_avant": int(ici[:premier].sum()), "xg_avant": float(cumul.iloc[premier - 1]),
                  "courbe": [[0.0, 0.0], *([float(a), float(b)] for a, b in zip(t[ici], cumul[ici]))], "buts": [[float(a), float(b)] for a, b in zip(t[ici & e["but"].astype(bool)], cumul[ici & e["but"].astype(bool)])]}
    return {**r, "minutes_buts": ouverture["buts"]}
