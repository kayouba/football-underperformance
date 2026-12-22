"""Tests des contrôles X11 à X14."""

import numpy as np
import pandas as pd
import pytest

from src import controles, exploratoire, panel, simulation
from tests.test_simulation import monde


@pytest.fixture(scope="module")
def petit():
    w, i = monde(300), np.arange(300)
    w["matchs"] = w["matchs"].assign(dom=[f"club {k}" for k in i % 20], ext=[f"club {k}" for k in (i + 1 + i // 20) % 20])
    t = panel.recalibrer(simulation.simuler(w, np.random.default_rng(5)))
    return t, w["matchs"], panel.construire(t, w["matchs"])


def test_dix_minutes_egale_un_comptage_a_la_main(petit):
    tirs, matchs, p = petit
    r, ecart = exploratoire.dix_minutes(tirs, matchs, p), exploratoire.cours_du_jeu(tirs, matchs, p)
    cas = {"domine_encaisse": [], "equilibre": []}
    for k in range(len(p)):
        t = k % panel.MINUTES
        if 15 <= t <= 80 and ecart[k] > -0.5:
            cas["domine_encaisse" if ecart[k] >= 0.5 else "equilibre"].append(p["encaisse"].iloc[k:k + 10].max())
    assert len(cas["domine_encaisse"]) > 100
    assert all(r[n] == pytest.approx(np.mean(v)) for n, v in cas.items())


def test_corriger_retrouve_un_effet_connu():
    # Machine inventée : elle lit 80 % de l'effet (en log) et part de 0,95.
    alea, vrai = np.random.default_rng(0), np.repeat([1.0, 1.1, 1.25], 200)
    rr = 0.95 * vrai**0.8 * np.exp(alea.normal(0, 0.01, len(vrai)))
    s = pd.DataFrame({"forme": "match", "vrai": vrai, "rr": rr})
    s = pd.concat([s, pd.DataFrame({"forme": "periode", "vrai": 1.0, "rr": [0.9] * 5})])
    r = controles.corriger(s, 0.95 * 1.2**0.8)
    assert r["match"]["rr"] == pytest.approx(1.2, abs=0.01) and r["match"]["bas"] < 1.2 < r["match"]["haut"]
    assert controles.corriger(s, 0.9)["periode"]["rr"] == pytest.approx(1, abs=0.01)


def test_compatibilite_compte_les_mondes_aussi_bas():
    s = pd.DataFrame({"forme": "match", "vrai": 1.0, "rr": [0.9, 0.95, 1.0, 1.1]})
    assert controles.compatibilite(s, 0.96)["match 1"]["part"] == 0.5


def test_glissantes_regarde_les_dix_minutes_qui_commencent(petit, monkeypatch):
    p, vu = petit[2], {}
    monkeypatch.setattr(controles.analyses, "h1", lambda q: vu.setdefault("q", q))
    controles.glissantes(p)
    q = vu["q"]
    assert q["minute"].max() == 80
    for k in q.index[::997]:
        assert q["encaisse"].loc[k] == p["encaisse"].iloc[k:k + 10].max()
