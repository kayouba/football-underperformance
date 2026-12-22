"""Table équipe × minute : qui a gâché quoi avant chaque minute, et qui encaisse."""

import numpy as np
import pandas as pd

MINUTES = 90  # minutes 0 à 89 : le temps réglementaire


def recalibrer(tirs):
    """Ajoute `xg_cal` : xG multiplié par le ratio buts/xG de la saison (hors penalty)."""
    base = tirs[tirs["est_tir"] & ~tirs["penalty"]]
    somme = base.groupby("saison")[["but", "xg"]].sum()
    return tirs.assign(xg_cal=tirs["xg"] * tirs["saison"].map(somme["but"] / somme["xg"]))


def horloge(tirs):
    """Minute de jeu ; le temps additionnel connu de la 1re période est rangé à la minute 44."""
    if "horloge" in tirs:  # horloge déjà fournie (StatsBomb, vraie fin de match)
        return tirs["horloge"].to_numpy()
    return np.where(tirs["mi_temps"] == 1, np.minimum(tirs["minute"], 44), tirs["minute"])


def force_equipes(tirs, matchs, col="xg_cal"):
    """xG pour, xG contre et tirs par match de chaque équipe sur les AUTRES matchs de la saison."""
    jeu = tirs[tirs["est_tir"] & ~tirs["penalty"]]
    par_match = jeu.groupby(["match_id", "camp"])[col]
    xg, tirs_ = (t.unstack(fill_value=0.0).reindex(matchs["match_id"], fill_value=0.0)[["h", "a"]].to_numpy(float)
                 for t in (par_match.sum(), par_match.size().astype(float)))
    m = matchs[["match_id", "championnat", "saison"]].reset_index(drop=True)
    lignes = pd.concat([m.assign(camp=c, club=matchs[n].to_numpy(), pour=xg[:, i], contre=xg[:, 1 - i], tirs=tirs_[:, i])
                        for i, (c, n) in enumerate((("h", "dom"), ("a", "ext")))], ignore_index=True)
    g = lignes.groupby(["championnat", "saison", "club"])
    for c in ("pour", "contre", "tirs"):
        lignes[c] = (g[c].transform("sum") - lignes[c]) / (g[c].transform("size") - 1)
    return lignes.set_index(["match_id", "camp"])[["pour", "contre", "tirs"]]


def _derniere_valeur(valeurs, lignes, minutes, n, duree):
    """Plus grande valeur vue jusqu'à la fin de chaque minute (les cumuls ne baissent jamais)."""
    grille = np.zeros((n, duree))
    np.maximum.at(grille, (lignes, minutes), valeurs)
    return np.maximum.accumulate(grille, axis=1)


def _avant(grille, debut=0.0):
    """Décale d'une minute : la valeur connue AVANT la minute, jamais pendant."""
    return np.hstack([np.full((len(grille), 1), debut), grille[:, :-1]])


def etats(tirs, matchs, col="xg_cal", avec_penalties=False, duree=MINUTES):
    """Tableaux match × minute : buts à la minute, puis score, xG gâché et dernier but AVANT la minute."""
    t = tirs.sort_values(["match_id", "tir_id"])
    n = len(matchs)
    i = pd.Index(matchs["match_id"]).get_indexer(t["match_id"])
    minute = horloge(t)
    if (pd.Series(minute).groupby(i).diff() < 0).any():
        raise ValueError("l'horloge recule dans un match")
    garde = minute < duree
    i, minute, t = i[garde], minute[garde], t[garde]
    est_but = t["but"].to_numpy()
    dernier = np.full((n, duree), -1.0)
    np.maximum.at(dernier, (i[est_but], minute[est_but]), minute[est_but])
    e = {"dernier_but": _avant(np.maximum.accumulate(dernier, axis=1), -1.0)}
    for camp in "ha":
        marque = (t["camp_but"] == camp).to_numpy()
        buts = np.zeros((n, duree))
        np.add.at(buts, (i[marque], minute[marque]), 1)
        utile = t[col].where((t["camp"] == camp) & t["est_tir"] & ~t["penalty"], 0.0)
        cumul = utile.groupby(i).cumsum().to_numpy()
        total = _derniere_valeur(cumul, i, minute, n, duree)
        # L'exposition peut inclure les penalties (variante) ; la domination du jour ne les compte jamais.
        expo = t[col].where((t["camp"] == camp) & t["est_tir"], 0.0).groupby(i).cumsum().to_numpy() if avec_penalties else cumul
        au_but = _derniere_valeur(expo[est_but], i[est_but], minute[est_but], n, duree)
        e[f"buts_{camp}"] = buts
        e[f"score_{camp}"] = _avant(buts.cumsum(axis=1))
        e[f"gache_{camp}"] = _avant(_derniere_valeur(expo, i, minute, n, duree) - au_but)
        e[f"cree_{camp}"] = _avant(total)
        nombre = np.zeros((n, duree))
        tire = (utile > 0).to_numpy()
        np.add.at(nombre, (i[tire], minute[tire]), 1)
        e[f"tirs_{camp}"] = _avant(nombre.cumsum(axis=1))
    return e


def _repeter(colonne, duree):
    """Répète une catégorie sur toutes les minutes, sans recopier le texte (mémoire)."""
    c = pd.Categorical(colonne)
    return pd.Categorical.from_codes(np.repeat(c.codes, duree), c.categories)


def construire(tirs, matchs, col="xg_cal", avec_penalties=False, duree=MINUTES):
    """Une ligne par équipe et par minute (0 à 89), avec le résultat `encaisse`."""
    matchs = matchs.reset_index(drop=True)
    e, n = etats(tirs, matchs, col, avec_penalties, duree), len(matchs)
    minute = np.tile(np.arange(duree), n)
    force = force_equipes(tirs, matchs, col)
    blocs = []
    for camp, adv in (("h", "a"), ("a", "h")):
        f = force.loc[pd.MultiIndex.from_product([matchs["match_id"], [camp]])].to_numpy()
        g = force.loc[pd.MultiIndex.from_product([matchs["match_id"], [adv]])].to_numpy()
        blocs.append(pd.DataFrame({
            "match": np.repeat(np.arange(n), duree), "minute": minute, "domicile": float(camp == "h"),
            "encaisse": (e[f"buts_{adv}"] > 0).ravel().astype(float),
            "gache": e[f"gache_{camp}"].ravel(), "gache_adv": e[f"gache_{adv}"].ravel(),
            "cree": e[f"cree_{camp}"].ravel(), "cree_adv": e[f"cree_{adv}"].ravel(),
            "tirs": e[f"tirs_{camp}"].ravel(), "tirs_adv": e[f"tirs_{adv}"].ravel(),
            "moy_tirs": np.repeat(f[:, 2], duree), "moy_tirs_adv": np.repeat(g[:, 2], duree),
            "ecart": (e[f"score_{camp}"] - e[f"score_{adv}"]).ravel(),
            "depuis_but": minute - e["dernier_but"].ravel(),
            "att": np.repeat(np.log(f[:, 0]), duree), "def": np.repeat(np.log(f[:, 1]), duree),
            "att_adv": np.repeat(np.log(g[:, 0]), duree), "def_adv": np.repeat(np.log(g[:, 1]), duree),
            "championnat": _repeter(matchs["championnat"], duree),
            "saison": _repeter(matchs["saison"], duree)}))
    return pd.concat(blocs, ignore_index=True)
