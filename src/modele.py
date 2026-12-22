"""Risque d'encaisser à chaque minute : régression de Poisson, erreurs groupées par match."""

import numpy as np
import pandas as pd

ECART = [-np.inf, -2, -1, 0, 1, np.inf]
DEPUIS = [0, 5, 10, 20, 30, 45, np.inf]
ETAPES = {"brut": [], "+ temps depuis le dernier but": ["temps"], "+ score et domicile": ["temps", "score"],
          "+ force des équipes": ["temps", "score", "force"],
          "+ xG adverses": ["temps", "score", "force", "adverse"]}


def _indicatrices(serie, prefixe):
    """Une colonne 0/1 par catégorie, sauf la plus fréquente qui sert de référence."""
    d = pd.get_dummies(serie, prefix=prefixe, dtype=float)
    return d.drop(columns=d.sum().idxmax())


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
    return pd.concat(x, axis=1) if x else pd.DataFrame(index=p.index)


def poisson(y, X, strate, groupe, tours=30, tol=1e-9):
    """Poisson avec un effet libre par strate (la minute) ; renvoie coefficients et covariance groupée."""
    y, x = np.asarray(y, float), np.asarray(X, float)
    strate, groupe = np.asarray(strate), np.asarray(groupe)
    x = x - x.mean(axis=0)
    beta, total = np.zeros(x.shape[1]), np.bincount(strate, y)
    for _ in range(tours):
        r = np.exp(x @ beta)
        mu = r * (total / np.bincount(strate, r))[strate]
        # Centrer x dans chaque minute revient à estimer un effet propre à chaque minute.
        moy = np.column_stack([np.bincount(strate, mu * c) for c in x.T]) / np.maximum(total, 1e-300)[:, None]
        xc = x - moy[strate]
        hess = xc.T @ (xc * mu[:, None])
        pas = np.linalg.solve(hess, xc.T @ (y - mu))
        beta += pas
        if np.abs(pas).max() < tol:
            break
    else:
        raise RuntimeError("le modèle n'a pas convergé")
    residu = y - mu
    score = np.column_stack([np.bincount(groupe, residu * c) for c in xc.T])
    inv, g = np.linalg.inv(hess), len(np.unique(groupe))
    cov = inv @ (score.T @ score) @ inv * g / (g - 1)
    noms = list(X.columns)
    return pd.Series(beta, noms), pd.DataFrame(cov, noms, noms)


def risque_relatif(coef, cov, nom):
    """exp(coefficient) et son intervalle à 95 %."""
    b, s = coef[nom], np.sqrt(cov.loc[nom, nom])
    return {"rr": np.exp(b), "bas": np.exp(b - 1.96 * s), "haut": np.exp(b + 1.96 * s)}


def estimer(p, exposition, blocs, strate=None):
    """Risque relatif de chaque colonne d'exposition, avec les contrôles demandés."""
    X = pd.concat([exposition, ajustements(p, blocs)], axis=1)
    coef, cov = poisson(p["encaisse"], X, p["minute"] if strate is None else strate, p["match"])
    return pd.DataFrame({c: risque_relatif(coef, cov, c) for c in exposition.columns}).T
