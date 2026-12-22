"""Contrôles avec StatsBomb : même match, autre xG ; vraie fin de match ; expulsions ; tournois ; temps mort."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src import analyses, modele, panel

PAUSE = 60  # la 2de période commence à la case 60 : aucune 1re période ne dure aussi longtemps


def apparier_clubs(a, b):
    """Associe les noms de clubs de deux sources d'après leurs résultats (date, lieu, score), par championnat."""
    noms = {}
    for ligue in sorted(set(a["championnat"])):
        x, y = (_parcours(m[m["championnat"] == ligue]) for m in (a, b))
        accord = np.array([[len(x[i] & y[j]) for j in y] for i in x])
        for i, j in zip(*linear_sum_assignment(-accord)):
            noms[ligue, list(y)[j]] = list(x)[i]
    return noms


def _parcours(m):
    """Ensemble des (date, lieu, score) de chaque club."""
    jour, vu = pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d"), {}
    for d, h, e, bh, be in zip(jour, m["dom"], m["ext"], m["buts_dom"], m["buts_ext"]):
        vu.setdefault(h, set()).add((d, "dom", bh, be))
        vu.setdefault(e, set()).add((d, "ext", bh, be))
    return vu


def memes_matchs(us, sb):
    """Table des matchs communs : identifiants Understat et StatsBomb, avec vérification du score."""
    noms = apparier_clubs(us, sb)
    sb = sb.assign(**{c: [noms[k] for k in zip(sb["championnat"], sb[c])] for c in ("dom", "ext")})
    return us.merge(sb, on=["championnat", "dom", "ext"], suffixes=("_us", "_sb"))


def rouges(p, evenements, matchs, horloge):
    """Avant chaque minute : équipe réduite (elle a plus de rouges) ou adversaire réduit."""
    r = evenements[evenements["genre"] == "Rouge"].merge(matchs[["match_id", "dom"]], on="match_id")
    n, duree = len(matchs), int(p["minute"].max()) + 1
    i, clock = pd.Index(matchs["match_id"]).get_indexer(r["match_id"]), horloge(r)
    g = np.zeros((2, n, duree))
    for k, dom in enumerate((True, False)):
        ici = ((r["equipe"] == r["dom"]) == dom).to_numpy() & (clock < duree)
        np.add.at(g[k], (i[ici], clock[ici]), 1)
    avant = np.concatenate([np.zeros((2, n, 1)), g.cumsum(axis=2)[:, :, :-1]], axis=2)
    ecart = (avant - avant[::-1]).ravel()
    return pd.DataFrame({"equipe_reduite": (ecart > 0).astype(float), "adversaire_reduit": (ecart < 0).astype(float)}, index=p.index)


def h1_avec_rouges(p, reduit):
    """H1 en contrôlant l'infériorité numérique, et risque relatif associé aux rouges."""
    r = modele.estimer(p, pd.concat([p[["gache"]], reduit], axis=1), modele.COMPLET)
    return {"gache": analyses._avec_p(r.loc["gache"]), **{c: r.loc[c].to_dict() for c in reduit}}


def panel_complet(tirs, evenements, matchs):
    """Table équipe × minute jusqu'à la vraie fin de chaque période, temps additionnel compris."""
    fin = evenements[evenements["genre"] == "Half End"].groupby(["match_id", "periode"])["minute"].max().unstack().reindex(matchs["match_id"])
    fin1, fin2 = fin[1].to_numpy(int), fin[2].to_numpy(int) - 45 + PAUSE
    t = tirs.assign(horloge=np.where(tirs["mi_temps"] == 1, tirs["minute"], tirs["minute"] - 45 + PAUSE))
    p = panel.construire(t, matchs, duree=int(fin2.max()) + 1)
    i, case = p["match"].to_numpy(), p["minute"].to_numpy()
    joue = lambda c: np.where(c < PAUSE, c, fin1[i] + 1 + c - PAUSE)
    p["depuis_but"], p["case"] = joue(case) - joue(case - p["depuis_but"]), case
    p["minute"] = joue(case)
    return p[(case <= fin1[i]) | ((case >= PAUSE) & (case <= fin2[i]))].reset_index(drop=True)


def h1_tournois(p):
    """H1 dans les tournois : trop peu de matchs par équipe pour mesurer la force, donc sans ce contrôle."""
    p = p.assign(**{c: np.log(np.exp(p[c]).mean()) for c in ("att", "att_adv")}, moy_tirs=p["moy_tirs"].mean(), moy_tirs_adv=p["moy_tirs"].mean())
    return analyses.h1(p, ["temps", "score", "adverse", "domination"])


def temps_mort(evenements):
    """Secondes entre chaque but du temps réglementaire et l'engagement qui suit."""
    e = evenements[evenements["periode"] <= 2].copy()
    e["s"] = pd.to_timedelta(e["temps"]).dt.total_seconds()
    but = (e["genre"] == "Own Goal For") | ((e["genre"] == "Shot") & e["but"].astype(bool))
    e["reprise"] = e["s"].where(e["genre"] == "Engagement").groupby([e["match_id"], e["periode"]]).bfill()
    return (e["reprise"] - e["s"])[but].dropna()
