"""X16 (section 12 du protocole) : les attaques dangereuses qui finissent sans tir, invisibles pour les xG."""

import gzip
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from src import analyses, modele, panel
from src.donnees import RACINE

DELAI = 30  # secondes : la punition « dans la foulée »


def dans_surface(lieu):
    """Vrai si le point est dans la surface adverse (terrain StatsBomb de 120 × 80)."""
    return bool(lieu) and lieu[0] >= 102 and 18 <= lieu[1] <= 62


def _action(e):
    """Nature d'un événement pour une attaque : tir, penalty, surface, passe ratée, hors-jeu, ou rien."""
    genre = e["type"]["name"]
    if genre == "Shot":
        return "penalty" if e["shot"]["type"]["name"] == "Penalty" else "tir"
    if genre == "Pass" and dans_surface(e["pass"]["end_location"]):
        issue = e["pass"].get("outcome", {}).get("name")
        return {None: "surface", "Pass Offside": "hors-jeu"}.get(issue, "passe ratée")
    if genre == "Carry" and dans_surface(e["carry"]["end_location"]) and not dans_surface(e["location"]):
        return "surface"
    return None


def attaques_du_match(evenements, match_id=0):
    """Une ligne par attaque dangereuse : qui, quand, et comment elle finit."""
    lignes = {}
    for e in evenements:
        if e["period"] > 2 or e["team"]["name"] != e["possession_team"]["name"]:
            continue
        nature = _action(e)
        if nature is None:
            continue
        a = lignes.setdefault(e["possession"], {"match_id": match_id, "possession": e["possession"], "equipe": e["team"]["name"], "periode": e["period"],
                                                "debut": nature, "tir": False, "but": False})
        a.update(minute=e["minute"], temps=e["timestamp"], ordre=e["index"], fin=nature)
        a["tir"] |= nature in ("tir", "penalty")
        a["but"] |= e.get("shot", {}).get("outcome", {}).get("name") == "Goal"
    return [a for a in lignes.values() if a["debut"] != "penalty"]


def collecter(cfg, matchs, processus=12):
    """Relit les matchs de championnat en version compressée (environ 440 Mo) et ne garde que les attaques."""
    chemin = RACINE / cfg["attaques"]
    if not chemin.exists():
        def un_match(i):
            demande = urllib.request.Request(f"{cfg['url']}events/{i}.json", headers={"Accept-Encoding": "gzip"})
            for essai in range(4):
                try:
                    with urllib.request.urlopen(demande, timeout=60) as r:
                        corps = r.read()
                        return attaques_du_match(json.loads(gzip.decompress(corps) if r.headers.get("Content-Encoding") == "gzip" else corps), i)
                except OSError:
                    if essai == 3:
                        raise

        with ThreadPoolExecutor(processus) as pool:
            pd.DataFrame([a for lot in pool.map(un_match, matchs["match_id"].tolist()) for a in lot]).to_parquet(chemin, index=False)
    return pd.read_parquet(chemin)


def invisibles(attaques):
    """X16a : part des attaques dangereuses sans aucun tir, et façon dont elles finissent."""
    sans = attaques[~attaques["tir"]]
    par_equipe = attaques.groupby(["match_id", "equipe"])["tir"].agg(["size", "sum"])
    return {"attaques": len(attaques), "part_sans_tir": float((~attaques["tir"]).mean()), "fins": sans["fin"].value_counts(normalize=True).to_dict(),
            "par_equipe_et_match": float(par_equipe["size"].mean()), "sans_tir_par_equipe": float((par_equipe["size"] - par_equipe["sum"]).mean())}


def panel_avortees(attaques, tirs, matchs):
    """Table équipe × minute où l'exposition compte les attaques avortées au lieu des xG."""
    a = attaques[~attaques["tir"]].merge(matchs[["match_id", "saison", "dom"]], on="match_id")
    a = a.assign(camp=np.where(a["equipe"] == a["dom"], "h", "a"), poids=1.0, but=False, camp_but=None, mi_temps=a["periode"])
    t = tirs.assign(poids=0.0)
    colonnes = ["match_id", "saison", "camp", "poids", "but", "camp_but", "mi_temps", "periode", "minute", "temps", "ordre"]
    tout = pd.concat([a[colonnes], t[colonnes]]).sort_values(["match_id", "periode", "temps", "ordre"], ignore_index=True)
    return panel.construire(tout.assign(tir_id=np.arange(len(tout)), est_tir=True, penalty=False), matchs, col="poids")


def h1_avortees(p, q):
    """X16b : H1 avec le xG gâché et les attaques avortées (par 10) dans le même modèle."""
    x = pd.DataFrame({"xg": p["gache"], "avortees": q["gache"] / 10})
    dom = modele.domination(q, k_xg=20.0)[["dom_xg", "dom_xg_adv"]].add_prefix("avort_")
    X = pd.concat([x, modele.ajustements(p, modele.COMPLET), (q["gache_adv"] / 10).rename("avort_adv"), dom], axis=1)
    coef, cov = modele.poisson(p["encaisse"], X, p["minute"], p["match"])
    r = {n: analyses._avec_p(modele.risque_relatif(coef, cov, n)) for n in x}
    return {**r, "matchs": int(p["match"].nunique()), "moyenne_avortees": float(q["gache"].mean()), "part_10_ou_plus": float((q["gache"] >= 10).mean())}


def dans_la_foulee(attaques, tirs, matchs, fins=None, delai=DELAI):
    """X16c : part des attaques suivies d'un but encaissé dans les `delai` secondes, selon leur fin.

    `fins` = secondes jouées par match : donne le repère, la part encaissée en `delai` secondes prises au hasard.
    """
    dom = matchs.set_index("match_id")["dom"]
    a = attaques[~attaques["but"]].reset_index(drop=True).assign(cle=lambda d: d.index, s=lambda d: pd.to_timedelta(d["temps"]).dt.total_seconds())
    a["camp"] = np.where(a["equipe"] == a["match_id"].map(dom), "h", "a")
    b = tirs[tirs["but"]].assign(s=lambda d: pd.to_timedelta(d["temps"]).dt.total_seconds())[["match_id", "periode", "s", "camp_but"]]
    m = a.merge(b, on=["match_id", "periode"], suffixes=("", "_but"))
    puni = m.loc[(m["camp_but"] != m["camp"]) & (m["s_but"] > m["s"]) & (m["s_but"] <= m["s"] + delai), "cle"].unique()
    a["puni"] = a["cle"].isin(puni)
    sortie = {}
    for nom, g in (("sans tir", a[~a["tir"]]), ("tir sans but", a[a["tir"]])):
        ic = stats.binomtest(int(g["puni"].sum()), len(g)).proportion_ci(method="wilson")
        sortie[nom] = {"attaques": len(g), "punies": int(g["puni"].sum()), "part": float(g["puni"].mean()), "bas": float(ic.low), "haut": float(ic.high)}
    n1, n2 = (sortie[c]["punies"] for c in ("sans tir", "tir sans but"))
    r, e = sortie["sans tir"]["part"] / max(sortie["tir sans but"].get("part") or 0, 1e-9), 1.96 * np.sqrt(1 / max(n1, 1) + 1 / max(n2, 1))
    sortie["rapport"] = {"rr": float(r), "bas": float(r * np.exp(-e)), "haut": float(r * np.exp(e))}
    if fins is not None:
        sortie["au hasard"] = float(len(b) / (2 * fins.sum() / delai))
    return sortie


def secondes_jouees(evenements):
    """Durée jouée de chaque match, temps additionnel compris, sans les prolongations."""
    f = evenements[(evenements["genre"] == "Half End") & (evenements["periode"] <= 2)]
    return pd.to_timedelta(f["temps"]).dt.total_seconds().groupby([f["match_id"], f["periode"]]).max().groupby("match_id").sum()
