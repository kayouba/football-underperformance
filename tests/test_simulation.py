"""Tests du simulateur sur un petit monde inventé."""

import numpy as np
import pandas as pd
import pytest

from src import modele, panel, simulation


def monde(n=600):
    pool = np.array([[0.05, 0.05, 1, 0], [0.4, 0.4, 1, 0], [0.76, 0.76, 1, 1], [0.0, 1.0, 0, 0]])
    m = pd.DataFrame({"match_id": np.arange(n), "saison": 0, "championnat": "X"})
    return {"matchs": m, "minute": np.full(90, np.log(0.12)), "base": np.zeros((2, n)), "ecart": np.zeros(5),
            "depuis": np.zeros(6), "forme": {"domination": 0.3, "rythme": 0.1},
            "forme_danger": {"domination": 0.4, "rythme": 0.1}, "pool": pool, "facteur": 1.0,
            "qualite": {"minute": np.zeros(90), "base": np.zeros((2, n)), "ecart": np.zeros(5), "depuis": np.zeros(6)}}


def test_exposition_du_simulateur_egale_celle_du_pipeline(monkeypatch):
    vus, vrai = [], simulation._apres_minute

    def espion(gache, *reste):
        vrai(gache, *reste)
        vus.append(gache.copy())

    monkeypatch.setattr(simulation, "_apres_minute", espion)
    w = monde()
    t = simulation.simuler(w, np.random.default_rng(0))
    e = panel.etats(t, w["matchs"], col="xg")
    attendu = np.stack(vus, axis=2)[:, :, :-1]
    assert t["match_id"].nunique() > 590
    assert np.allclose(e["gache_h"][:, 1:], attendu[0]) and np.allclose(e["gache_a"][:, 1:], attendu[1])


def test_meme_graine_meme_resultat():
    a, b = (simulation.simuler(monde(50), np.random.default_rng(3)) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("rr", [1.0, 1.5])
def test_retrouve_l_effet_injecte(rr):
    w = monde(3000)
    e = panel.etats(simulation.simuler(w, np.random.default_rng(1), rr=rr, forme="aucune"), w["matchs"], col="xg")
    y = np.concatenate([e["buts_a"].ravel(), e["buts_h"].ravel()])
    X = pd.DataFrame({"gache": np.concatenate([e["gache_h"].ravel(), e["gache_a"].ravel()])})
    minute, groupe = np.tile(np.arange(90), 6000), np.tile(np.repeat(np.arange(3000), 90), 2)
    r = modele.risque_relatif(*modele.poisson(y, X, minute, groupe), "gache")
    assert r["bas"] < rr < r["haut"] and r["haut"] / r["bas"] < 1.2


def test_but_contre_son_camp_au_bon_format():
    t = simulation.simuler(monde(200), np.random.default_rng(2))
    csc = t[~t["est_tir"]]
    assert len(csc) and (csc["camp"] != csc["camp_but"]).all() and csc["but"].all()


def test_agrandir():
    g = simulation.agrandir(monde(100), 3)
    assert len(g["matchs"]) == 300 and g["base"].shape == (2, 300) and g["matchs"]["saison"].nunique() == 3
