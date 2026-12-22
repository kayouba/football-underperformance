"""Tests des analyses exploratoires."""

import numpy as np
import pandas as pd

from src import exploratoire as x
from src import panel
from tests.test_panel import match, tir

M = pd.DataFrame({"match_id": [1, 2], "championnat": "X", "saison": 2015, "dom": ["A", "B"], "ext": ["B", "A"], "date": pd.to_datetime(["2015-08-01", "2015-08-08"])})


def donnees_test():
    t = pd.concat([match([tir(10, "h", 0.6), tir(30, "a", 0.1, but=True), tir(92, "a", 0.2, but=True)]), match([tir(1, "h", 0.1), tir(2, "a", 0.1)], 2)], ignore_index=True)
    return t, panel.construire(t, M)


def test_recent_ne_voit_ni_la_minute_ni_le_futur():
    g = np.zeros((2, 1, 90))
    g[0, 0, 20] = 1
    r = x._recent(g, 1, 15)[0, 0]
    assert r[20] == 0 and r[21] == 1 and r[35] == 1 and r[36] == 0 and r.sum() == 15
    assert np.flatnonzero(x._recent(g, 6, 10)[0, 0]).tolist() == [26, 27, 28, 29, 30]


def test_cours_du_jeu_symetrique():
    t, p = donnees_test()
    e = x.cours_du_jeu(t, M, p).to_numpy().reshape(2, 2, 90)
    assert np.allclose(e[0], -e[1]) and e[0, 0, 11] > 0.5 and e[0, 0, 10] == 0 and e[0, 0, 26] == 0


def test_issue_du_match():
    t, p = donnees_test()
    assert x._issues(t, M, pd.Index([0, 1]), minute=20).tolist() == [2, 0]
    assert x._zero_zero(p, 20).index.tolist() == [0, 1] and x._zero_zero(p, 60).index.tolist() == [1]


def test_fenetres_alignees():
    _, p = donnees_test()
    e = p["encaisse"].to_numpy().reshape(-1, 9, 10).max(axis=2).ravel()
    q = p[p["minute"] % 10 == 0].assign(e=e)
    assert q.loc[q["e"] == 1, ["match", "domicile", "minute"]].to_numpy().tolist() == [[0, 1, 30]]
