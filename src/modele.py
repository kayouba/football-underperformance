"""Risque d'encaisser à chaque minute : régression de Poisson, erreurs groupées par match."""

import numpy as np
import pandas as pd
from scipy import sparse

from src import panel

ECART = [-np.inf, -2, -1, 0, 1, np.inf]
DEPUIS = [0, 5, 10, 20, 30, 45, np.inf]
ETAPES = {"brut": [], "+ temps depuis le dernier but": ["temps"], "+ score et domicile": ["temps", "score"],
          "+ force des équipes": ["temps", "score", "force"],
          "+ xG adverses": ["temps", "score", "force", "adverse"]}
COMPLET = [*ETAPES["+ xG adverses"], "domination"]  # modèle retenu dans le notebook 03


def _indicatrices(serie, prefixe):
    """Une colonne 0/1 par catégorie, sauf la plus fréquente qui sert de référence."""
    d = pd.get_dummies(serie, prefix=prefixe, dtype="float32")
    return d.loc[:, d.any()].drop(columns=d.sum().idxmax())


def ajustements(p, blocs):
    """Colonnes de contrôle demandées, prêtes pour la régression."""
    x = []
    if "temps" in blocs:
        x.append(_indicatrices(pd.cut(p["depuis_but"], DEPUIS), "depuis"))
    if "score" in blocs:
        x += [_indicatrices(pd.cut(p["ecart"], ECART), "ecart"), p[["domicile"]]]
    if "force" in blocs:
        x += [p[["att", "def", "att_adv", "def_adv"]], _indicatrices(p["championnat"], "ch"), _indicatrices(p["saison"], "s")]
    if "adverse" in blocs:
        x.append(p[["gache_adv"]])
    if "domination" in blocs:
        x.append(domination(p))
    return pd.concat(x, axis=1) if x else pd.DataFrame(index=p.index)


def domination(p, k_xg=4.0, k_tirs=20.0):
    """Domination du jour : xG et tirs créés depuis le coup d'envoi, comparés à ce que l'équipe fait d'habitude.

    Pas de remise à zéro après un but. Les constantes k évitent de surinterpréter les premières minutes.
    """
    joue, d = p["minute"] / panel.MINUTES, {}
    for camp in ("", "_adv"):
        for nom, vu, habitude, k in (("xg", p["cree" + camp], np.exp(p["att" + camp]), k_xg),
                                     ("tirs", p["tirs" + camp], p["moy_tirs" + camp], k_tirs)):
            d[f"dom_{nom}{camp}"] = ((vu - habitude * joue) / (k + habitude * joue)).astype("float32")
    return pd.DataFrame(d)


def poisson(y, X, strate, groupe, tours=60, tol=1e-7, paquet=90_000, depart=None):
    """Poisson avec un effet libre par strate (la minute) ; renvoie coefficients et covariance groupée."""
    y, x, noms = np.asarray(y, float), np.asarray(X, np.float32), list(X.columns)
    strate, groupe = pd.factorize(strate)[0], pd.factorize(groupe)[0]
    total, n = np.bincount(strate, y), len(y)
    # On avance par paquets de lignes pour limiter la mémoire.
    paquets = [slice(i, i + paquet) for i in range(0, n, paquet)]
    par_strate = [_somme_par(strate[b], len(total)) for b in paquets]
    beta = np.zeros(x.shape[1]) if depart is None else np.asarray(depart, float)

    def attendu(beta):
        r = np.exp(np.concatenate([x[b] @ beta for b in paquets]))
        return r * (total / np.bincount(strate, r))[strate]

    def courbure(mu):
        # Centrer x dans chaque minute revient à estimer un effet propre à chaque minute.
        hess, somme = 0.0, 0.0
        for b, S in zip(paquets, par_strate):
            w = x[b] * mu[b, None].astype("float32")
            hess, somme = hess + (x[b].T @ w).astype(float), somme + S @ w
        moy = somme / np.maximum(total, 1e-300)[:, None]
        return hess - moy.T @ (moy * total[:, None]), moy

    for tour in range(tours):
        mu = attendu(beta)
        if tour < 2:  # ensuite la courbure ne bouge presque plus : inutile de la recalculer
            hess, moy = courbure(mu)
        pas = np.linalg.solve(hess, sum(x[b].T.astype(float) @ (y[b] - mu[b]) for b in paquets))
        beta = beta + pas
        if np.abs(pas).max() < tol:
            break
    else:
        raise RuntimeError("le modèle n'a pas convergé")
    mu = attendu(beta)
    hess, moy = courbure(mu)
    residu, g = y - mu, groupe.max() + 1
    score = sum(_somme_par(groupe[b], g) @ (x[b] * residu[b, None]) for b in paquets)
    score = score - sparse.csr_matrix((residu, (groupe, strate)), shape=(g, len(total))) @ moy
    inv = np.linalg.inv(hess)
    cov = inv @ (score.T @ score) @ inv * g / (g - 1)
    return pd.Series(beta, noms), pd.DataFrame(cov, noms, noms)


def _somme_par(code, n):
    """Matrice creuse qui additionne les lignes portant le même code."""
    return sparse.csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(n, len(code)))


def risque_relatif(coef, cov, nom):
    """exp(coefficient) et son intervalle à 95 %."""
    b, s = coef[nom], np.sqrt(cov.loc[nom, nom])
    return {"rr": np.exp(b), "bas": np.exp(b - 1.96 * s), "haut": np.exp(b + 1.96 * s)}


def estimer(p, exposition, blocs, strate=None):
    """Risque relatif de chaque colonne d'exposition, avec les contrôles demandés."""
    X = pd.concat([exposition, ajustements(p, blocs)], axis=1)
    coef, cov = poisson(p["encaisse"], X, p["minute"] if strate is None else strate, p["match"])
    return pd.DataFrame({c: risque_relatif(coef, cov, c) for c in exposition.columns}).T
