"""Tests de H1, H2, H3 et de la règle de verdict."""

import numpy as np
import pandas as pd
import pytest

from src import analyses, panel
from tests.test_panel import match, tir


def monde(*listes):
    t = pd.concat([match(l, k + 1) for k, l in enumerate(listes)], ignore_index=True)
    m = pd.DataFrame({"match_id": range(1, len(listes) + 1), "championnat": "X", "saison": 2015})
    m["dom"], m["ext"] = ["A", "B"] * (len(m) // 2) + ["A"] * (len(m) % 2), ["B", "A"] * (len(m) // 2) + ["B"] * (len(m) % 2)
    return t, m, panel.construire(t, m)


@pytest.mark.parametrize("bas, haut, attendu", [(1.11, 1.3, "Confirmé"), (0.7, 0.9, "L'inverse est vrai"),
                                                (0.95, 1.05, "Non soutenu"), (0.85, 0.95, "Non concluant"), (1.0, 1.2, "Non concluant")])
def test_verdict(bas, haut, attendu):
    assert analyses.verdict({"bas": bas, "haut": haut}) == attendu


def test_verdict_fragile():
    r = {"bas": 0.80, "haut": 0.90}
    assert analyses.verdict(r) == "L'inverse est vrai" and analyses.verdict(r, analyses.BIAIS) == "Non concluant"


def test_h2_fenetre_ordre_et_score():
    lignes = [tir(5, "a", 0.1, but=True), tir(20, "h", 0.4), tir(20, "a", 0.2, but=True), tir(40, "h", 0.5, but=True),
              tir(50, "a", 0.1, but=True), tir(60, "h", 0.35), tir(71, "a", 0.1, but=True), tir(80, "h", 0.9)]
    t, m, p = monde(lignes, [tir(1, "h", 0.1), tir(2, "a", 0.1)])
    g = analyses.grosses_occasions(t, m, p)
    assert g["minute"].tolist() == [20, 40, 60]           # la 80e est trop tardive
    assert g["encaisse"].tolist() == [1, 1, 0]            # même minute ; 10 min ; 11 min
    assert g["ratee"].tolist() == [1, 0, 1]
    assert g["ecart"].tolist() == [-1, -2, -2]            # score juste avant le tir


def test_h2_but_dans_la_minute_mais_avant_le_tir_ne_compte_pas():
    t, m, p = monde([tir(20, "a", 0.2, but=True), tir(20, "h", 0.4)], [tir(1, "h", 0.1), tir(2, "a", 0.1)])
    g = analyses.grosses_occasions(t, m, p)
    assert g["encaisse"].tolist() == [0] and g["ecart"].tolist() == [-1]


def test_h2_contexte_de_la_bonne_equipe():
    t, m, p = monde([tir(3, "h", 0.1), tir(20, "a", 0.4)], [tir(1, "h", 0.1), tir(2, "a", 0.1)])
    g = analyses.grosses_occasions(t, m, p)
    assert g["domicile"].tolist() == [0] and g["minute"].tolist() == [20] and g["gache_adv"].iloc[0] == pytest.approx(0.1)


def test_h3_compte_les_trois_issues():
    fond = [tir(10, "h", 0.4), tir(30, "h", 0.4), tir(40, "a", 0.1)]
    t, m, p = monde(fond + [tir(70, "h", 0.2, but=True), tir(75, "a", 0.2, but=True)], fond + [tir(60, "a", 0.2, but=True)],
                    fond + [tir(91, "h", 0.2, but=True)], [tir(5, "h", 0.9, but=True)], [tir(10, "h", 0.1), tir(11, "a", 0.1)])
    r = analyses.h3(t, m, p)
    assert (r["matchs_00"], r["matchs"]) == (4, 3) and [r[k]["n"] for k in ("marque", "encaisse", "personne")] == [1, 1, 1]


def test_penalties_dans_l_exposition_seulement():
    t = match([tir(5, "h", 0.76, penalty=True), tir(9, "h", 0.2)])
    e = panel.etats(t, pd.DataFrame({"match_id": [1]}), avec_penalties=True)
    assert e["gache_h"][0, 10] == pytest.approx(0.96) and e["cree_h"][0, 10] == pytest.approx(0.2) and e["tirs_h"][0, 10] == 1


def test_exemples_choisis_par_la_regle():
    """Le plus gros écart gagne, et l'issue vient du premier but après l'heure de jeu."""
    import pandas as pd

    from src import analyses, panel
    from tests.test_panel import match, tir

    def m(i, xg, *buts):
        return match([tir(10, "h", xg), tir(12, "a", 0.05), *buts], i)

    t = pd.concat([m(1, 0.8, tir(70, "a", 0.1, but=True)), m(2, 0.9, tir(75, "a", 0.1, but=True)), m(3, 0.7, tir(80, "h", 0.2, but=True)), m(4, 0.6)], ignore_index=True)
    M = pd.DataFrame({"match_id": [1, 2, 3, 4], "championnat": "X", "saison": 2015, "dom": list("ABCD"), "ext": list("BADC"), "date": pd.Timestamp("2015-08-01"), "buts_dom": [0, 0, 1, 0], "buts_ext": [1, 1, 0, 0]})
    e = analyses.exemples_h3(t, M, panel.construire(t, M))
    assert [x["affiche"] for x in e] == ["C 1-0 D", "B 0-1 A", "D 0-0 C"]
    assert e[1]["buts"]["adversaire"][0][0] == 76 and e[1]["favori"] == "B"
