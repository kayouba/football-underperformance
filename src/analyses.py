"""Les tests du protocole : H1, H2, H3, verdict et analyses de sensibilité."""

import numpy as np
import pandas as pd
from scipy import stats

from src import modele, panel

LIMITE = 1.10          # plus petit effet qui compte
BIAIS = 0.96           # biais connu de la méthode (notebook 03), pour la mention « fragile »
TRANCHES = [-1, 0, 0.25, 0.5, 1, 1.5, np.inf]
NOMS_TRANCHES = ["0", "0 à 0,25", "0,25 à 0,5", "0,5 à 1", "1 à 1,5", "plus de 1,5"]


def _avec_p(ligne):
    """Ajoute la p-value bilatérale, déduite de l'effet et de son intervalle."""
    z = np.log(ligne["rr"]) / (np.log(ligne["haut"] / ligne["bas"]) / 3.92)
    return {**{k: float(v) for k, v in ligne.items()}, "p": float(2 * stats.norm.sf(abs(z)))}


def h1(p, blocs=modele.COMPLET):
    """Risque relatif d'encaisser pour +1 xG gâché."""
    r = _avec_p(modele.estimer(p, p[["gache"]], blocs).loc["gache"])
    return {**r, "matchs": int(p["match"].nunique()), "lignes": len(p), "buts": int(p["encaisse"].sum())}


def h1_tranches(p):
    """Risque relatif par tranche de xG gâché, par rapport à « rien gâché »."""
    t = pd.cut(p["gache"], TRANCHES, labels=NOMS_TRANCHES)
    r = modele.estimer(p, pd.get_dummies(t, dtype=float).drop(columns="0"), modele.COMPLET)
    return r.assign(minutes=t.value_counts(), buts=p.groupby(t, observed=True)["encaisse"].sum().astype(int))


def verdict(r, biais=1.0):
    """Règle de verdict du protocole, éventuellement après correction du biais connu."""
    bas, haut = r["bas"] / biais, r["haut"] / biais
    if bas > LIMITE:
        return "Confirmé"
    if haut < 1 / LIMITE:
        return "L'inverse est vrai"
    if bas > 1 / LIMITE and haut < LIMITE:
        return "Non soutenu"
    return "Non concluant"


def grosses_occasions(tirs, matchs, p, seuil=0.3, duree=10):
    """Une ligne par grosse occasion : ratée ou non, contexte avant le tir, et encaisse-t-on ensuite ?"""
    t = tirs.sort_values(["match_id", "tir_id"]).reset_index(drop=True)
    t["i"], t["clock"] = pd.Index(matchs["match_id"]).get_indexer(t["match_id"]), panel.horloge(t)
    for camp in "ha":
        marque = (t["camp_but"] == camp).astype(int)
        t[f"avant_{camp}"] = marque.groupby(t["i"]).cumsum() - marque
    g = t[t["est_tir"] & ~t["penalty"] & (t["xg"] >= seuil) & (t["clock"] < panel.MINUTES - duree)]
    g = g.groupby(["i", "camp", "clock"]).tail(1)
    buts = t.loc[t["but"], ["i", "clock", "tir_id", "camp_but"]]
    suite = g[["i", "camp", "clock", "tir_id"]].reset_index().merge(buts, on="i", suffixes=("", "_but"))
    contre = (suite["camp_but"] != suite["camp"]) & (suite["tir_id_but"] > suite["tir_id"]) & (suite["clock_but"] <= suite["clock"] + duree)
    dom = g["camp"] == "h"
    # Le contexte (force, domination) vient de la ligne équipe × minute correspondante.
    ligne = np.where(dom, 0, len(matchs) * panel.MINUTES) + g["i"] * panel.MINUTES + g["clock"]
    return p.iloc[ligne].reset_index(drop=True).assign(
        ratee=(~g["but"]).to_numpy(float), xg_tir=g["xg_cal"].to_numpy(), encaisse=g.index.isin(suite.loc[contre, "index"]).astype(float),
        ecart=np.where(dom, g["avant_h"] - g["avant_a"], g["avant_a"] - g["avant_h"]))


def h2(tirs, matchs, p, seuil=0.3):
    """Encaisse-t-on plus après une grosse occasion ratée que marquée ?"""
    g = grosses_occasions(tirs, matchs, p, seuil)
    X = pd.concat([g[["ratee", "xg_tir"]], modele.ajustements(g, ["score", "force", "domination"])], axis=1)
    r = _avec_p(modele.risque_relatif(*modele.poisson(g["encaisse"], X, g["minute"] // 15, g["match"]), "ratee"))
    taux = g.groupby("ratee")["encaisse"].agg(["mean", "size"])
    return {**r, "taux_ratee": float(taux.loc[1, "mean"]), "n_ratee": int(taux.loc[1, "size"]), "taux_marquee": float(taux.loc[0, "mean"]),
            "n_marquee": int(taux.loc[0, "size"]), "matchs": int(g["match"].nunique())}


def h3(tirs, matchs, p, minute=60, ecart_xg=0.5):
    """À 0-0 à l'heure de jeu : l'équipe qui a créé nettement plus marque-t-elle le but suivant ?"""
    d = p[(p["domicile"] == 1) & (p["minute"] == minute) & (p["depuis_but"] == minute + 1)]
    ecart = d.set_index("match")["gache"] - d.set_index("match")["gache_adv"]
    ecart = ecart[ecart.abs() >= ecart_xg]
    t = tirs.sort_values(["match_id", "tir_id"])
    t = t.assign(i=pd.Index(matchs["match_id"]).get_indexer(t["match_id"]), clock=panel.horloge(t))
    premier = t[t["but"] & t["clock"].between(minute, panel.MINUTES - 1)].groupby("i")["camp_but"].first().reindex(ecart.index)
    favori = pd.Series(np.where(ecart > 0, "h", "a"), ecart.index)
    issue = np.where(premier.isna(), "personne", np.where(premier == favori, "marque", "encaisse"))
    r = {"matchs": len(issue), "matchs_00": len(d)}
    for nom in ("marque", "encaisse", "personne"):
        k = int((issue == nom).sum())
        ic = stats.binomtest(k, len(issue)).proportion_ci(method="wilson")
        r[nom] = {"part": k / len(issue), "bas": float(ic.low), "haut": float(ic.high), "n": k}
    return r


def sensibilite(tirs, matchs, p):
    """Les six variantes du protocole."""
    return {
        "Seulement à égalité": h1(p[p["ecart"] == 0]),
        "Sans les minutes 44 à 52": h1(p[~p["minute"].between(44, 52)]),
        "xG bruts": h1(panel.construire(tirs, matchs, col="xg")),
        "Sans contrôle de domination": h1(p, modele.ETAPES["+ xG adverses"]),
        "Avec les penalties": h1(panel.construire(tirs, matchs, avec_penalties=True)),
        "H2, seuil à 0,2 xG": h2(tirs, matchs, p, seuil=0.2)}


def exemples_h3(tirs, matchs, p, minute=60, ecart_xg=0.5):
    """Le match de H3 au plus gros écart de xG pour chaque issue : une règle, pas un choix à la main."""
    d = p[(p["domicile"] == 1) & (p["minute"] == minute) & (p["depuis_but"] == minute + 1)].set_index("match")
    ecart = d["gache"] - d["gache_adv"]
    ecart = ecart[ecart.abs() >= ecart_xg].sort_values(key=abs, ascending=False)
    t = tirs.assign(i=pd.Index(matchs["match_id"]).get_indexer(tirs["match_id"]), clock=panel.horloge(tirs)).sort_values(["i", "tir_id"])
    t = t[(t["clock"] < panel.MINUTES) & t["i"].isin(ecart.index)]
    premier = t[t["but"]].groupby("i")["camp_but"].first()
    trouves = {}
    for i, e in ecart.items():
        fav, adv = ("h", "a") if e > 0 else ("a", "h")
        trouves.setdefault("personne" if i not in premier else "marque" if premier[i] == fav else "encaisse", (i, fav, adv))
    return [_raconter(t[t["i"] == trouves[k][0]], matchs.loc[trouves[k][0]], k, *trouves[k][1:]) for k in ("marque", "encaisse", "personne")]


def _raconter(t, m, issue, fav, adv):
    """Ce qu'il faut pour dessiner un match. Understat compte les minutes à partir de 0 : on affiche +1."""
    r = {"issue": issue, "affiche": f"{m['dom']} {m['buts_dom']}-{m['buts_ext']} {m['ext']}", "date": f"{m['date']:%d/%m/%Y}",
         "favori": m["dom"] if fav == "h" else m["ext"], "courbes": {}, "buts": {}}
    for nom, camp in (("favori", fav), ("adversaire", adv)):
        z = t[(t["camp"] == camp) & t["est_tir"] & ~t["penalty"]]
        cumul = z["xg_cal"].cumsum()
        r["courbes"][nom] = ([0, *(z["clock"] + 1), 90], [0, *cumul, z["xg_cal"].sum()])
        r["buts"][nom] = [(int(b["clock"]) + 1, float(z.loc[z["tir_id"] <= b["tir_id"], "xg_cal"].sum())) for _, b in t[t["camp_but"] == camp].iterrows()]
    r["penalties_rates"] = [int(c) + 1 for c in t.loc[t["penalty"] & ~t["but"] & (t["camp"] == fav), "clock"]]
    return r
