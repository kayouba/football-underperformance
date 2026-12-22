"""Contrôles X11 à X15 (section 11 du protocole) : les analyses exploratoires passent aussi l'épreuve des mondes simulés."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import analyses, exploratoire, modele, panel, simulation


def compatibilite(simu, observe):
    """X11 : dans chaque scénario simulé, part des mondes où l'estimation est aussi basse que la nôtre."""
    return {f"{forme} {vrai:g}": {"mondes": len(g), "part": float((g["rr"] <= observe).mean()), "moyenne": float(np.exp(np.log(g["rr"]).mean()))}
            for (forme, vrai), g in simu.groupby(["forme", "vrai"])}


def corriger(simu, observe):
    """X11 : effet réel qui donnerait en moyenne notre estimation, intervalle fondé sur la dispersion des mondes."""
    g = simu[simu["forme"] == "match"].assign(log=lambda d: np.log(d["rr"]), v=lambda d: np.log(d["vrai"]))
    pente, base = np.polyfit(g["v"], g["log"], 1)
    marge = 1.96 * (g["log"] - base - pente * g["v"]).std(ddof=2)
    # Pour « periode », seul l'effet nul a été simulé : on garde la pente et la dispersion, on change le point de départ.
    bases = {"match": base, "periode": np.log(simu.loc[simu["forme"] == "periode", "rr"]).mean()}
    return {f: {n: float(np.exp((np.log(observe) + d - b) / pente)) for n, d in (("rr", 0), ("bas", -marge), ("haut", marge))} for f, b in bases.items()}


def glissantes(p, duree=10):
    """X15 : H1 à l'horizon de 10 minutes, mesurée à chaque minute plutôt que sur un seul découpage."""
    e = p["encaisse"].to_numpy().reshape(-1, panel.MINUTES)
    suite = np.lib.stride_tricks.sliding_window_view(e, duree, axis=1).max(axis=2)
    vu = p["minute"] <= panel.MINUTES - duree
    return analyses.h1(p[vu].assign(encaisse=suite.ravel()))


def mesurer(tirs, matchs, p):
    """Les chiffres publiés de H1, X1, X3, X6 et X13, à plat : un nom, une valeur."""
    x3 = exploratoire.contre_le_cours(tirs, matchs, p)
    g, x13 = x3["sur_buts_pendant_siege"], x3["dix_minutes"]
    e = p["encaisse"].to_numpy().reshape(-1, panel.MINUTES)
    tard = np.hstack([e[:, 9:], np.full((len(e), 9), np.nan)]).ravel()
    vu = ~np.isnan(tard)
    x1 = exploratoire.apres_rate(tirs, matchs, p, {"avec domination": modele.COMPLET})["avec domination"]
    return {"H1": analyses.h1(p)["rr"], **{f"X1, {n}": r["rr"] for n, r in x1.items()},
            "X3, part des buts contre le cours": g["par_subit"] / (g["par_domine"] + g["par_subit"]), "X3, risque quand on domine": x3["rr_encaisse_domine"]["rr"],
            "X6, fenêtres de 10 minutes": exploratoire.fenetres(p)["rr"], "X6, 9 minutes plus tard": analyses.h1(p[vu].assign(encaisse=tard[vu]))["rr"],
            "X13, domine et encaisse": x13["domine_encaisse"], "X13, équilibre": x13["equilibre"], "X13, risque quand on domine": x13["rr_domine"]["rr"]}


def _seulement_glissantes(tirs, matchs, p):
    return {"X15": glissantes(p)["rr"]}


def un_monde(monde, graine, forme, calcul):
    """Un monde sans effet, passé dans les analyses demandées."""
    tirs = panel.recalibrer(simulation.simuler(monde, np.random.default_rng(graine), 1.0, forme))
    return {"forme": forme, "graine": graine, **calcul(tirs, monde["matchs"], panel.construire(tirs, monde["matchs"]))}


def lancer(monde, plan, chemin, processus=4, calcul=mesurer):
    """X12 et X15 : lance les mondes sans effet en parallèle et garde le résultat dans un fichier csv."""
    if chemin.exists():
        return pd.read_csv(chemin)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with ProcessPoolExecutor(processus) as pool:
        futurs = [pool.submit(un_monde, monde, 50_000 + 1000 * k + g, s["forme"], calcul) for k, s in enumerate(plan) for g in range(s["n"])]
        r = pd.DataFrame([f.result() for f in futurs])
    r.to_csv(chemin, index=False)
    return r


def situer(mondes, vrai):
    """Pour chaque chiffre : moyenne et étendue (95 %) des mondes sans effet, face au vrai résultat."""
    lignes = {}
    for forme, g in mondes.groupby("forme"):
        for nom, v in vrai.items():
            m, e = g[nom].mean(), g[nom].std()
            lignes[f"{nom} ({forme})"] = {"vrai": v, "sans_effet": m, "bas": m - 1.96 * e, "haut": m + 1.96 * e, "ecart_types": (v - m) / e}
    return pd.DataFrame(lignes).T


def corriger_fenetres(r, mondes):
    """X15 : effet et intervalle divisés par ce que la méthode trouve en moyenne quand il n'y a rien."""
    m = mondes.groupby("forme")["X15"].agg(["mean", "max", lambda v: (v >= r["rr"]).mean()])
    m.columns = ["mean", "max", "part"]
    return {f: {"sans_effet": float(l["mean"]), "part_aussi_haut": float(l["part"]), **{k: r[k] / float(l["mean"]) for k in ("rr", "bas", "haut")}} for f, l in m.iterrows()}
