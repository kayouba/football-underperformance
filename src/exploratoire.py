"""Analyses exploratoires X1 à X10 (section 10 du protocole). Aucune ne change le verdict."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src import analyses, donnees, modele, panel

RETARDS = {"1 à 5 min": (1, 5), "6 à 10 min": (6, 10), "11 à 15 min": (11, 15)}
SIEGE, FENETRE = 0.5, 15  # cours du jeu : écart de xG sur les 15 minutes précédentes
SANS_DOMINATION = ["temps", "score", "force"]


def _grille(tirs, matchs, poids, camp_col="camp", duree=panel.MINUTES):
    """Somme de `poids` par équipe et par minute, dans l'ordre des lignes du panel (domicile puis extérieur)."""
    n, clock = len(matchs), panel.horloge(tirs)
    i = pd.Index(matchs["match_id"]).get_indexer(tirs["match_id"])
    g = np.zeros((2, n, duree))
    for k, camp in enumerate("ha"):
        ici = (tirs[camp_col] == camp).to_numpy() & (clock < duree)
        np.add.at(g[k], (i[ici], clock[ici]), np.asarray(poids, float)[ici])
    return g


def _recent(g, debut, fin):
    """Somme sur les minutes t-fin à t-debut, sans jamais regarder la minute t."""
    c = np.concatenate([np.zeros((*g.shape[:2], fin + 1)), g.cumsum(axis=2)], axis=2)
    n = g.shape[2]
    return c[:, :, fin + 1 - debut:fin + 1 - debut + n] - c[:, :, :n]


def _simple(r):
    return {k: float(r[k]) for k in ("rr", "bas", "haut")}


def apres_rate(tirs, matchs, p, versions={"avec domination": modele.COMPLET, "sans domination": modele.ETAPES["+ xG adverses"]}):
    """X1 : risque d'encaisser après une grosse occasion ratée, contre un moment sans grosse occasion."""
    rate = tirs["est_tir"] & ~tirs["penalty"] & ~tirs["but"] & (tirs["xg"] >= 0.3)
    g = _grille(tirs, matchs, rate)
    depuis = p["depuis_but"].to_numpy()
    x = {}
    for nom, (a, b) in RETARDS.items():
        # Un raté d'avant le dernier but ne compte plus : on coupe la fenêtre au dernier but.
        total = np.zeros(g.size, bool)
        for d in range(a, b + 1):
            total |= (_recent(g, d, d).ravel() > 0) & (d < depuis)
        x[nom] = total.reshape(g.shape)
    X = pd.DataFrame({**{n: v.ravel() for n, v in x.items()}, **{f"adv {n}": v[::-1].ravel() for n, v in x.items()}}, index=p.index).astype(float)
    sortie = {}
    for nom, blocs in versions.items():
        r = modele.estimer(p, X, blocs)
        sortie[nom] = {n: {**_simple(r.loc[n]), "minutes": int(X[n].sum())} for n in RETARDS}
    return sortie


def _zero_zero(p, minute=60):
    """Matchs à 0-0 avant la minute donnée, vus du côté de l'équipe à domicile."""
    d = p[(p["domicile"] == 1) & (p["minute"] == minute) & (p["depuis_but"] == minute + 1)]
    return d.set_index("match")


def _issues(tirs, matchs, index, minute=60):
    """0 : plus de but, 1 : le domicile marque ensuite, 2 : l'extérieur marque ensuite."""
    t = tirs.assign(i=pd.Index(matchs["match_id"]).get_indexer(tirs["match_id"]), clock=panel.horloge(tirs)).sort_values(["i", "tir_id"])
    premier = t[t["but"] & t["clock"].between(minute, panel.MINUTES - 1)].groupby("i")["camp_but"].first().reindex(index)
    return premier.map({"h": 1, "a": 2}).fillna(0).to_numpy(int)


def attendu_h3(appris, vise, tours=500, graine=0):
    """X2 : issues attendues d'après la seule force des équipes. `appris` et `vise` = (tirs, matchs, panel)."""
    force = ["att", "def", "att_adv", "def_adv"]
    da, dv = _zero_zero(appris[2]), _zero_zero(vise[2])
    ya = _issues(appris[0], appris[1], da.index)
    ecart = dv["gache"] - dv["gache_adv"]
    dv = dv[ecart.abs() >= 0.5]
    yv, dom = _issues(vise[0], vise[1], dv.index), (ecart[ecart.abs() >= 0.5] > 0).to_numpy()
    Xa, Xv = sm.add_constant(da[force]).to_numpy(), sm.add_constant(dv[force]).to_numpy()
    favori = np.where(dom, 1, 2)
    reel = np.c_[yv == favori, yv == 3 - favori, yv == 0].astype(float)

    def prevoir(lignes):
        q = sm.MNLogit(ya[lignes], Xa[lignes]).fit(disp=0, method="newton").predict(Xv)
        k = np.arange(len(q))
        return np.c_[q[k, favori], q[k, 3 - favori], q[:, 0]]

    alea, tirages = np.random.default_rng(graine), []
    attendu = prevoir(np.arange(len(ya)))
    for _ in range(tours):
        q, b = prevoir(alea.integers(0, len(ya), len(ya))), alea.integers(0, len(yv), len(yv))
        tirages.append(np.r_[q[b].mean(0), (reel - q)[b].mean(0)])
    bas, haut = np.percentile(tirages, [2.5, 97.5], axis=0)
    noms = ("marque", "encaisse", "personne")
    return {"matchs": len(yv), "matchs_appris": len(ya),
            **{n: {"observe": reel[:, k].mean(), "attendu": attendu[:, k].mean(), "attendu_bas": bas[k], "attendu_haut": haut[k],
                   "ecart": (reel - attendu)[:, k].mean(), "ecart_bas": bas[k + 3], "ecart_haut": haut[k + 3]} for k, n in enumerate(noms)}}


def cours_du_jeu(tirs, matchs, p):
    """Écart de xG hors penalty sur les 15 minutes précédentes, pour chaque ligne du panel."""
    xg = tirs["xg_cal"].where(tirs["est_tir"] & ~tirs["penalty"], 0.0)
    r = _recent(_grille(tirs, matchs, xg), 1, FENETRE)
    return pd.Series((r - r[::-1]).ravel(), p.index)


def dix_minutes(tirs, matchs, p):
    """X13, utilisé par X3 : part des équipes qui encaissent dans les 10 minutes suivantes, selon le cours du jeu, comptée directement."""
    ecart, fin = cours_du_jeu(tirs, matchs, p), panel.MINUTES - 10
    g = np.pad(p["encaisse"].to_numpy().reshape(-1, panel.MINUTES), ((0, 0), (0, 9)))
    suite = np.lib.stride_tricks.sliding_window_view(g, 10, axis=1).max(axis=2).ravel()
    vu = p["minute"].between(FENETRE, fin)
    X = pd.DataFrame({"domine": ecart >= SIEGE, "subit": ecart <= -SIEGE}).astype(float)
    r = modele.estimer(p.assign(encaisse=suite)[vu], X[vu], SANS_DOMINATION).loc["domine"]
    d, s = X["domine"] == 1, X["subit"] == 1
    return {"domine_encaisse": float(suite[vu & d].mean()), "domine_marque": float(suite[vu & s].mean()),
            "equilibre": float(suite[vu & ~d & ~s].mean()), "rr_domine": _simple(r)}


def contre_le_cours(tirs, matchs, p):
    """X3 : buts selon le cours du jeu, et risque d'encaisser de l'équipe qui domine."""
    ecart, vu = cours_du_jeu(tirs, matchs, p), p["minute"] >= FENETRE
    domine, subit = (ecart >= SIEGE) & vu, (ecart <= -SIEGE) & vu
    buts = _grille(tirs, matchs, tirs["but"], "camp_but").ravel()  # buts marqués par l'équipe de la ligne
    X = pd.DataFrame({"domine": domine, "subit": subit}).astype(float)
    r = modele.estimer(p[vu], X[vu], SANS_DOMINATION)
    total = buts[vu].sum()
    return {"buts": int(total), "part_buts_domine": buts[domine].sum() / total, "part_buts_subit": buts[subit].sum() / total,
            "part_minutes_siege": float(domine[vu].mean() * 2), "matchs": len(matchs),
            "sur_buts_pendant_siege": {"par_domine": int(buts[domine].sum()), "par_subit": int(buts[subit].sum())},
            "dix_minutes": dix_minutes(tirs, matchs, p),
            "rr_encaisse_domine": _simple(r.loc["domine"]), "rr_encaisse_subit": _simple(r.loc["subit"])}


def contres(tirs, matchs, p):
    """X4 : tirs et buts adverses en contre, selon le cours du jeu. `tirs` porte la colonne `contre`."""
    ecart, vu = cours_du_jeu(tirs, matchs, p), p["minute"] >= FENETRE
    X = pd.DataFrame({"domine": ecart >= SIEGE, "subit": ecart <= -SIEGE}).astype(float)
    sortie = {"tirs_contre": int(tirs["contre"].sum()), "buts_contre": int((tirs["contre"] & tirs["but"]).sum()), "matchs": len(matchs),
              "part_tirs": float(tirs.loc[tirs["est_tir"], "contre"].mean()), "part_buts": float(tirs.loc[tirs["but"], "contre"].mean())}
    for nom, quoi in (("tir", tirs["contre"]), ("but", tirs["contre"] & tirs["but"])):
        subi = (_grille(tirs, matchs, quoi)[::-1].ravel() > 0).astype(float)
        r = modele.estimer(p.assign(encaisse=subi)[vu], X[vu], SANS_DOMINATION)
        sortie[f"rr_{nom}"] = {**_simple(r.loc["domine"]), "n": int(subi[vu].sum())}
    return sortie


def temps_additionnel(tirs, matchs):
    """X5 : xG gâché à la 90e minute, et but encaissé après."""
    p = panel.construire(tirs, matchs, duree=panel.MINUTES + 1)
    p = p[p["minute"] == panel.MINUTES].reset_index(drop=True)
    tard = tirs[tirs["but"] & (panel.horloge(tirs) >= panel.MINUTES)]
    contre = [matchs["match_id"].isin(tard.loc[tard["camp_but"] == c, "match_id"]) for c in "ah"]
    p["encaisse"] = np.concatenate(contre).astype(float)
    return {**analyses.h1(p), "taux": float(p["encaisse"].mean())}


def fenetres(p, duree=10):
    """X6 : neuf fenêtres de 10 minutes sans recouvrement, tout mesuré au début de chacune."""
    e = p["encaisse"].to_numpy().reshape(-1, panel.MINUTES // duree, duree).max(axis=2).ravel()
    return analyses.h1(p[p["minute"] % duree == 0].assign(encaisse=e))


def par_etat(p):
    """X7 : H1 à 0-0, puis après le premier but."""
    vierge = p["depuis_but"] == p["minute"] + 1
    sans = modele.ETAPES["+ xG adverses"]
    return {"à 0-0": analyses.h1(p[vierge]), "à 0-0, sans contrôle de domination": analyses.h1(p[vierge], sans),
            "après le premier but": analyses.h1(p[~vierge]), "après le premier but, sans contrôle de domination": analyses.h1(p[~vierge], sans)}


def par_saison(p):
    """X8 : H1 pour chaque saison du panel."""
    return {str(s): analyses.h1(p[p["saison"] == s]) for s in sorted(p["saison"].unique())}


def groupe_par_club(p, matchs):
    """X9a : H1 avec des erreurs groupées par club et saison."""
    club = np.concatenate([(matchs[c] + matchs["saison"].astype(str)).to_numpy() for c in ("dom", "ext")])
    X = pd.concat([p[["gache"]], modele.ajustements(p, modele.COMPLET)], axis=1)
    return _simple(modele.risque_relatif(*modele.poisson(p["encaisse"], X, p["minute"], np.repeat(club, panel.MINUTES)), "gache"))


def force_passee(tirs, matchs, p, mini=5):
    """X9b : H1 avec une force calculée sur les matchs déjà joués seulement (au moins 5)."""
    jeu = tirs[tirs["est_tir"] & ~tirs["penalty"]].groupby(["match_id", "camp"])["xg_cal"]
    xg, nb = (t.unstack(fill_value=0).reindex(matchs["match_id"], fill_value=0)[["h", "a"]].to_numpy(float) for t in (jeu.sum(), jeu.size()))
    n = len(matchs)
    l = pd.concat([pd.DataFrame({"club": matchs[c] + matchs["saison"].astype(str), "date": matchs["date"], "pour": xg[:, k], "contre": xg[:, 1 - k], "nb": nb[:, k]})
                   for k, c in enumerate(("dom", "ext"))], ignore_index=True)
    o = l.sort_values("date", kind="stable")
    g = o.groupby("club")
    joues = g.cumcount()
    avant = pd.DataFrame({c: (g[c].cumsum() - o[c]) / joues.where(joues > 0) for c in ("pour", "contre", "nb")}).sort_index()
    joues = joues.sort_index().to_numpy()
    ok = (joues[:n] >= mini) & (joues[n:] >= mini)
    a = avant.to_numpy()
    b = np.concatenate([a[n:], a[:n]])
    rep = lambda v: np.repeat(v, panel.MINUTES)
    q = p.assign(att=rep(np.log(a[:, 0])), **{"def": rep(np.log(a[:, 1]))}, att_adv=rep(np.log(b[:, 0])), def_adv=rep(np.log(b[:, 1])), moy_tirs=rep(a[:, 2]), moy_tirs_adv=rep(b[:, 2]))
    return analyses.h1(q[rep(np.concatenate([ok, ok]))])


def nouvelle_saison(cfg):
    """X10 : tirs et matchs de 2024/25, avec les mêmes nettoyages et contrôles que les autres saisons."""
    t = donnees.nettoyer(donnees.lire_archive(donnees.telecharger(cfg["source"])))
    t = donnees.ajouter_mi_temps(t[t["saison"].isin(cfg["saisons"]["nouvelle"])], cfg["zone_mi_temps"])
    m = donnees.table_matchs(t)
    retires = {"score faux": donnees.ecarts_score(m)["match_id"].tolist(), "xG absents": donnees.matchs_sans_xg(t)}
    m = m[~m["match_id"].isin(sum(retires.values(), []))].reset_index(drop=True)
    return panel.recalibrer(t[t["match_id"].isin(m["match_id"])]), m, retires


def diagnostic_fenetres(p, duree=10, retards=(0, 1, 2, 4, 6, 9)):
    """Après X6 : effet selon le début des fenêtres, puis risque à la minute t+k selon le xG gâché connu à t."""
    g = p["encaisse"].to_numpy().reshape(-1, panel.MINUTES)
    debuts, plus_tard = [], {}
    for debut in range(duree):
        k = (panel.MINUTES - debut) // duree
        e = g[:, debut:debut + k * duree].reshape(-1, k, duree).max(axis=2).ravel()
        ici = (p["minute"] >= debut) & (p["minute"] < debut + k * duree) & ((p["minute"] - debut) % duree == 0)
        debuts.append(analyses.h1(p[ici].assign(encaisse=e))["rr"])
    for k in retards:
        e = np.hstack([g[:, k:], np.full((len(g), k), np.nan)]).ravel()
        plus_tard[str(k)] = _simple(analyses.h1(p[~np.isnan(e)].assign(encaisse=e[~np.isnan(e)])))
    return {"moyenne": float(np.exp(np.mean(np.log(debuts)))), "mini": min(debuts), "maxi": max(debuts), "retards": plus_tard}


def heterogeneite(saisons):
    """Test de Cochran : les effets par saison varient-ils plus que le hasard ne le permet ?"""
    b = np.log([r["rr"] for r in saisons.values()])
    w = (3.92 / np.log([r["haut"] / r["bas"] for r in saisons.values()])) ** 2
    q = float((w * (b - (w * b).sum() / w.sum()) ** 2).sum())
    return {"q": q, "ddl": len(b) - 1, "p": float(stats.chi2.sf(q, len(b) - 1))}


def risque_en_10_minutes(p, x6, duree=10):
    """Traduction de X6 pour le grand public : combien encaissent, sur 100 équipes, sans puis avec 1 xG gâché."""
    e = p["encaisse"].to_numpy().reshape(-1, panel.MINUTES // duree, duree).max(axis=2).ravel()
    sans = 100 * float(e[(p.loc[p["minute"] % duree == 0, "gache"] == 0).to_numpy()].mean())
    return {"sans": sans, "avec": sans * x6["rr"], "bas": sans * x6["bas"], "haut": sans * x6["haut"]}
