"""Matchs simulés minute par minute, pour tester le pipeline quand on connaît la vérité."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import modele, panel


def proba_but(tirs):
    """Probabilité de but de chaque ligne : xG corrigé selon son niveau, moyenne pour les penalties, 1 pour un c.s.c."""
    jeu = tirs["est_tir"] & ~tirs["penalty"]
    z = np.log(tirs["xg"].clip(1e-4, 0.999) / (1 - tirs["xg"].clip(1e-4, 0.999)))
    fit = sm.Logit(tirs.loc[jeu, "but"].astype(float), sm.add_constant(z[jeu])).fit(disp=0)
    p = pd.Series(1.0, tirs.index)
    p[jeu] = fit.predict(sm.add_constant(z[jeu]))
    p[tirs["penalty"]] = tirs.loc[tirs["penalty"], "but"].mean()
    return p


def _profite_a(tirs):
    """Camp à qui profite l'action : le tireur, ou l'adversaire pour un but contre son camp."""
    return tirs["camp"].where(tirs["est_tir"], tirs["camp"].map({"h": "a", "a": "h"}))


def _grille(tirs, matchs, valeur):
    """Somme de `valeur` subie à chaque minute : lignes « domicile » d'abord, puis « extérieur »."""
    minute, n = panel.horloge(tirs), len(matchs)
    i, y = pd.Index(matchs["match_id"]).get_indexer(tirs["match_id"]), np.zeros((2, n, panel.MINUTES))
    for k, adv in enumerate("ah"):
        g = (minute < panel.MINUTES) & (_profite_a(tirs) == adv).to_numpy()
        np.add.at(y[k], (i[g], minute[g]), np.asarray(valeur, float)[g])
    return y


def _ajuster(y, X, p):
    """Modèle de rythme : effets de minute, de score, de temps depuis le but et partie fixe du match."""
    y, x = y.ravel(), X.to_numpy(float)
    beta, _ = modele.poisson(y, X, p["minute"], p["match"])
    eta = x @ beta.to_numpy()
    niveau = np.log(np.bincount(p["minute"], y) / np.bincount(p["minute"], np.exp(eta)))
    fixe = ~X.columns.str.startswith(("depuis_", "ecart_"))
    lire = lambda pre, bornes: np.array([beta.get(f"{pre}_{c}", 0.0) for c in pd.cut([], bornes).categories])
    return {"minute": niveau, "ecart": lire("ecart", modele.ECART), "depuis": lire("depuis", modele.DEPUIS),
            "base": (x[:, fixe] @ beta[fixe].to_numpy()).reshape(2, -1, panel.MINUTES)[:, :, 0],
            "mu": np.exp(eta + niveau[p["minute"]]).reshape(2, -1, panel.MINUTES)}


def calibrer(tirs, matchs):
    """Apprend sur de vrais matchs le nombre et la qualité des actions, SANS regarder le xG gâché."""
    matchs = matchs.reset_index(drop=True)
    p, proba = panel.construire(tirs, matchs), proba_but(tirs)
    X = modele.ajustements(p, ["temps", "score", "force"])
    nombre, buts = _grille(tirs, matchs, np.ones(len(tirs))), _grille(tirs, matchs, proba)
    a, b = _ajuster(nombre, X, p), _ajuster(buts, X, p)
    # Qualité = danger par action : ce qui change la proba de but en plus du nombre d'actions.
    qualite = {c: b[c] - a[c] for c in ("minute", "ecart", "depuis", "base")}
    qualite["minute"] = qualite["minute"] - np.log(proba.mean())
    jeu = tirs["est_tir"] & ~tirs["penalty"]
    return {"matchs": matchs, **{c: a[c] for c in ("minute", "ecart", "depuis", "base")}, "qualite": qualite,
            "forme": _forme(nombre, a["mu"], nombre), "forme_danger": _forme(buts, b["mu"], _grille(tirs, matchs, proba**2)),
            "pool": tirs.assign(p=proba)[["xg", "p", "est_tir", "penalty"]].to_numpy(float),
            "facteur": tirs.loc[jeu, "but"].sum() / tirs.loc[jeu, "xg"].sum()}


def _forme(obs, mu, bruit):
    """Écarts-types de la domination du jour (l'un monte, l'autre baisse) et du rythme du jour (les deux montent)."""
    obs, att, bruit = (v.sum(axis=2) for v in (obs, mu, bruit))
    exces = ((obs - att) ** 2 - bruit).sum() / (att**2).sum()
    commun = ((obs[0] - att[0]) * (obs[1] - att[1])).sum() / (att[0] * att[1]).sum()
    return {"domination": np.sqrt(max((exces - commun) / 2, 0)), "rythme": np.sqrt(max((exces + commun) / 2, 0))}


def agrandir(monde, saisons):
    """Rejoue le calendrier d'exploration sur `saisons` saisons, pour atteindre la taille de la confirmation."""
    m, annees = monde["matchs"], sorted(monde["matchs"]["saison"].unique())
    choix = [np.flatnonzero(m["saison"] == annees[k % len(annees)]) for k in range(saisons)]
    grand = pd.concat([m.iloc[c].assign(saison=k) for k, c in enumerate(choix)], ignore_index=True)
    grand["match_id"] = np.arange(len(grand))
    tous = np.concatenate(choix)
    qualite = {**monde["qualite"], "base": monde["qualite"]["base"][:, tous]}
    return {**monde, "matchs": grand, "base": monde["base"][:, tous], "qualite": qualite}


def _apres_minute(gache, i, camp, utile, but, n):
    """Met à jour le xG gâché après une minute : tout repart à zéro au dernier but, dans l'ordre des actions."""
    rang = np.arange(len(i))
    dernier = np.full(n, -1)
    np.maximum.at(dernier, i[but], rang[but])
    gache[:, dernier >= 0] = 0.0
    garde = rang > dernier[i]
    np.add.at(gache, (camp[garde], i[garde]), utile[garde])


def _du_jour(forme, z):
    """Effet du jour sur l'attaque subie par chaque camp, à partir de deux tirages normaux par match."""
    d, r = forme["domination"] * z[0], forme["rythme"] * z[1]
    return np.vstack([r - d, r + d]) - (forme["domination"] ** 2 + forme["rythme"] ** 2) / 2


def _tirer_forme(monde, rng, forme):
    """Niveau d'attaque et qualité du match, avec la forme du jour tirée au hasard."""
    base, base_q = monde["base"], monde["qualite"]["base"]
    if forme == "aucune":
        return base, base_q
    ampleur = np.sqrt(2) if forme == "periode" else 1.0  # même variance sur le match entier
    z = rng.normal(size=(2, base.shape[1]))
    jour, danger = (_du_jour({k: v * ampleur for k, v in monde[c].items()}, z) for c in ("forme", "forme_danger"))
    return base + jour, base_q + danger - jour


def _contexte(m, t, base, ecart, depuis):
    """Somme des effets de minute, de score et de temps depuis le dernier but."""
    return m["minute"][t] + base + m["ecart"][ecart] + m["depuis"][depuis]


def simuler(monde, rng, rr=1.0, forme="match"):
    """Simule tous les matchs ; `rr` = vrai risque relatif pour +1 xG gâché.

    `forme` : "aucune", "match" (domination du jour constante) ou "periode" (elle change à la mi-temps).
    """
    n, pool, q = len(monde["matchs"]), monde["pool"], monde["qualite"]
    # Ligne 0 = l'équipe à domicile SUBIT (donc l'extérieur attaque), ligne 1 = l'inverse.
    base, base_q = _tirer_forme(monde, rng, forme)
    score, gache, dernier = np.zeros((2, n), int), np.zeros((2, n)), np.full(n, -1)
    morceaux = []
    for t in range(panel.MINUTES):
        if t == 45 and forme == "periode":
            base, base_q = _tirer_forme(monde, rng, forme)
        d = np.clip(score[0] - score[1], -2, 2)
        ecart, depuis = np.vstack([d, -d]) + 2, np.searchsorted(modele.DEPUIS[1:-1], t - dernier)
        nb = rng.poisson(np.exp(_contexte(monde, t, base, ecart, depuis) + np.log(rr) * gache))
        subit, i = [np.repeat(a.ravel(), nb.ravel()) for a in np.indices((2, n))]
        ordre = np.lexsort((rng.random(len(i)), i))
        i, subit = i[ordre], subit[ordre]
        xg, p, est_tir, penalty = pool[rng.integers(len(pool), size=len(i))].T
        ordinaire = (est_tir == 1) & (penalty == 0)
        mult = np.where(ordinaire, np.exp(_contexte(q, t, base_q, ecart, depuis)[subit, i]), 1.0)
        xg, p, camp = np.minimum(xg * mult, 0.98), np.minimum(p * mult, 0.98 + 0.02 * (est_tir == 0)), 1 - subit
        but = rng.random(len(i)) < p
        _apres_minute(gache, i, camp, np.where(ordinaire, xg * monde["facteur"], 0.0), but, n)
        np.add.at(score, (camp[but], i[but]), 1)
        dernier[i[but]] = t
        morceaux.append(np.column_stack([i, np.full(len(i), t), camp, xg, but, est_tir, penalty]))
    return _en_tirs(np.vstack(morceaux), monde["matchs"])


def _en_tirs(a, matchs):
    """Met les actions simulées au format de la table des tirs."""
    a = a[np.argsort(a[:, 0], kind="stable")]
    profite, est_tir, but = np.where(a[:, 2] == 0, "h", "a"), a[:, 5] == 1, a[:, 4] == 1
    autre = np.where(profite == "h", "a", "h")
    i = a[:, 0].astype(int)
    return pd.DataFrame({"match_id": matchs["match_id"].to_numpy()[i], "tir_id": np.arange(len(a)), "minute": a[:, 1].astype(int),
                         "camp": np.where(est_tir, profite, autre), "xg": a[:, 3], "but": but, "est_tir": est_tir, "penalty": a[:, 6] == 1,
                         "camp_but": pd.Series(profite).where(but), "saison": matchs["saison"].to_numpy()[i],
                         "mi_temps": np.where(a[:, 1] < 45, 1, 2)})


def une_simulation(monde, graine, rr=1.0, forme="match", modeles=None):
    """Simule une fois, puis passe le pipeline : une ligne de résultat par modèle demandé."""
    tirs = panel.recalibrer(simuler(monde, np.random.default_rng(graine), rr, forme))
    p = panel.construire(tirs, monde["matchs"])
    return [{"modele": nom, "vrai": rr, "forme": forme, "graine": graine, **modele.estimer(p, p[["gache"]], blocs).loc["gache"]}
            for nom, blocs in modeles.items()]


def lancer(monde, plan, modeles, chemin, processus=4):
    """Lance le plan (une ligne par scénario) en parallèle, et garde les résultats dans un fichier csv."""
    if chemin.exists():
        return pd.read_csv(chemin)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    taches = [(monde, 1000 * k + g, s["rr"], s["forme"], modeles) for k, s in enumerate(plan) for g in range(s["n"])]
    with ProcessPoolExecutor(processus) as pool:
        futurs = [pool.submit(une_simulation, *t) for t in taches]
        r = pd.DataFrame([ligne for f in futurs for ligne in f.result()])
    chemin.parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(chemin, index=False)
    return r
