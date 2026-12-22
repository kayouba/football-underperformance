"""Tests de la table équipe × minute sur des matchs inventés."""

import numpy as np
import pandas as pd
import pytest

from src import panel


def match(lignes, match_id=1):
    """lignes = (minute, camp, xg, but, csc, penalty, mi_temps)."""
    t = pd.DataFrame(lignes, columns=["minute", "camp", "xg", "but", "csc", "penalty", "mi_temps"])
    t["match_id"], t["tir_id"] = match_id, np.arange(len(t)) + 100 * match_id
    t["est_tir"], t["xg_cal"], t["saison"] = ~t["csc"], t["xg"], 2015
    autre = t["camp"].map({"h": "a", "a": "h"})
    t["camp_but"] = t["camp"].where(~t["csc"], autre).where(t["but"])
    return t


def matchs(n=1):
    return pd.DataFrame({"match_id": range(1, n + 1)})


def tir(minute, camp, xg, but=False, csc=False, penalty=False, mi_temps=None):
    return (minute, camp, xg, but, csc, penalty, mi_temps or (1 if minute < 45 else 2))


def test_exposition_strictement_passee():
    e = panel.etats(match([tir(10, "h", 0.4)]), matchs())
    assert e["gache_h"][0, 10] == 0 and e["gache_h"][0, 11] == 0.4 and e["gache_h"][0, 89] == 0.4


def test_changer_le_futur_ne_change_pas_le_passe():
    a = panel.etats(match([tir(10, "h", 0.4), tir(50, "a", 0.3, but=True)]), matchs())
    b = panel.etats(match([tir(10, "h", 0.4), tir(50, "h", 0.9)]), matchs())
    for cle in ("gache_h", "gache_a", "score_h", "score_a", "dernier_but"):
        assert np.array_equal(a[cle][:, :51], b[cle][:, :51])


def test_remise_a_zero_apres_un_but_des_deux_cotes():
    e = panel.etats(match([tir(10, "h", 0.4), tir(12, "a", 0.2), tir(20, "a", 0.3, but=True)]), matchs())
    assert e["gache_h"][0, 20] == 0.4 and e["gache_h"][0, 21] == 0 and e["gache_a"][0, 21] == 0
    assert e["score_a"][0, 20] == 0 and e["score_a"][0, 21] == 1 and e["dernier_but"][0, 21] == 20


def test_ordre_dans_la_meme_minute():
    e = panel.etats(match([tir(10, "h", 0.4), tir(10, "a", 0.3, but=True), tir(10, "h", 0.1)]), matchs())
    assert e["gache_h"][0, 11] == pytest.approx(0.1)


def test_csc_et_penalty():
    e = panel.etats(match([tir(5, "h", 0.76, penalty=True), tir(9, "h", 0.2), tir(30, "h", 0.0, but=True, csc=True)]), matchs())
    assert e["gache_h"][0, 10] == pytest.approx(0.2)
    assert e["buts_a"][0, 30] == 1 and e["buts_h"].sum() == 0 and e["gache_h"][0, 31] == 0


def test_fin_a_la_90e_minute_et_mi_temps():
    e = panel.etats(match([tir(47, "h", 0.2, but=True, mi_temps=1), tir(45, "a", 0.1), tir(90, "a", 0.5, but=True)]), matchs())
    assert e["buts_h"].shape == (1, 90) and e["buts_h"][0, 44] == 1 and e["buts_a"].sum() == 0
    assert e["gache_a"][0, 46] == pytest.approx(0.1)


def test_domination_sans_remise_a_zero():
    e = panel.etats(match([tir(10, "h", 0.4), tir(20, "a", 0.3, but=True), tir(30, "h", 0.1)]), matchs())
    assert e["cree_h"][0, 31] == pytest.approx(0.5) and e["tirs_h"][0, 31] == 2 and e["tirs_h"][0, 30] == 1
    assert e["gache_h"][0, 31] == pytest.approx(0.1)


def test_match_sans_tir_d_une_equipe():
    e = panel.etats(match([tir(10, "h", 0.4)], match_id=2), matchs(2))
    assert e["gache_h"][0].sum() == 0 and e["gache_a"].sum() == 0 and e["gache_h"][1, 11] == 0.4


def test_force_exclut_le_match_etudie():
    t = pd.concat([match([tir(1, "h", x), tir(2, "a", 0.1)], i) for i, x in ((1, 0.9), (2, 0.2), (3, 0.4))])
    m = matchs(3).assign(championnat="X", saison=2015, dom="A", ext=["B", "C", "B"])
    m = pd.concat([m, m[m.match_id == 2].assign(match_id=4, dom="C", ext="B")], ignore_index=True)
    t = pd.concat([t, match([tir(1, "h", 0.5), tir(2, "a", 0.3)], 4)])
    f = panel.force_equipes(t, m)
    assert f.loc[(1, "h"), "pour"] == pytest.approx(0.3)
    assert f.loc[(1, "a"), "contre"] == pytest.approx((0.4 + 0.5) / 2)
