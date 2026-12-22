"""Tests des contrôles StatsBomb."""

import numpy as np
import pandas as pd
import pytest

from src import panel, robustesse
from tests.test_panel import match, tir


def test_apparier_clubs_sans_regarder_les_noms():
    a = pd.DataFrame({"championnat": "L", "date": ["2015-01-01", "2015-01-08", "2015-01-15"], "dom": ["A", "B", "C"], "ext": ["B", "C", "A"], "buts_dom": [1, 0, 2], "buts_ext": [0, 3, 2]})
    b = a.replace({"A": "Club Z", "B": "Club Y", "C": "Club X"})
    assert robustesse.apparier_clubs(a, b) == {("L", "Club Z"): "A", ("L", "Club Y"): "B", ("L", "Club X"): "C"}


def deux_matchs():
    t = pd.concat([match([tir(47, "h", 0.2, but=True, mi_temps=1), tir(45, "a", 0.1), tir(92, "a", 0.4, but=True)]), match([tir(1, "h", 0.1), tir(2, "a", 0.1)], 2)])
    m = pd.DataFrame({"match_id": [1, 2], "championnat": "X", "saison": 2015, "dom": ["A", "B"], "ext": ["B", "A"]})
    e = pd.DataFrame({"match_id": [1, 1, 2, 2, 1], "genre": ["Half End"] * 4 + ["Rouge"], "periode": [1, 2, 1, 2, 2], "minute": [48, 93, 45, 90, 60], "equipe": ["A"] * 5, "mi_temps": [1, 2, 1, 2, 2]})
    return t, m, e


def test_vraie_fin_de_match():
    t, m, e = deux_matchs()
    p = robustesse.panel_complet(t, e, m)
    dom = p[(p["match"] == 0) & (p["domicile"] == 1)]
    assert len(dom) == 49 + 49                                   # 0-48, puis 45-93
    assert dom["encaisse"].sum() == 1 and dom.loc[dom["encaisse"] == 1, "minute"].item() == 49 + 47
    assert dom.loc[dom["encaisse"] == 1, "depuis_but"].item() == 49 + 47 - 47


def test_rouges_avant_la_minute():
    t, m, e = deux_matchs()
    p = panel.construire(t, m)
    r = robustesse.rouges(p, e, m, panel.horloge)
    dom, ext = (r[(p["match"] == 0) & (p["domicile"] == d)].reset_index(drop=True) for d in (1, 0))
    assert dom["equipe_reduite"].iloc[60] == 0 and dom["equipe_reduite"].iloc[61] == 1 and ext["adversaire_reduit"].iloc[61] == 1
    assert r[p["match"] == 1].to_numpy().sum() == 0


def test_temps_mort():
    e = pd.DataFrame({"match_id": 1, "periode": 1, "temps": ["00:00:00.000", "00:10:00.000", "00:10:55.000", "00:30:00.000"], "genre": ["Engagement", "Shot", "Engagement", "Shot"], "but": [False, True, False, False]})
    assert robustesse.temps_mort(e).tolist() == [55.0]
