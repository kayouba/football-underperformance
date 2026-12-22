"""Tests de la lecture StatsBomb sur des événements inventés."""

import pandas as pd

from src import panel, statsbomb


def ev(index, periode, temps, minute, genre, equipe, **plus):
    return {"index": index, "period": periode, "timestamp": temps, "minute": minute, "second": 0, "type": {"name": genre}, "team": {"name": equipe}, **plus}


def tir(xg, but=False, genre="Open Play"):
    return {"shot": {"statsbomb_xg": xg, "outcome": {"name": "Goal" if but else "Saved"}, "type": {"name": genre}}}


BRUT = [ev(9, 2, "00:01:00.000", 46, "Shot", "B", **tir(0.2)), ev(5, 1, "00:47:00.000", 47, "Shot", "A", **tir(0.3, but=True)),
        ev(3, 1, "00:10:00.000", 10, "Own Goal For", "B"), ev(4, 1, "00:12:00.000", 12, "Pass", "A"),
        ev(6, 1, "00:48:00.000", 48, "Half End", "A"), ev(10, 2, "00:20:00.000", 65, "Foul Committed", "A", foul_committed={"card": {"name": "Second Yellow"}}),
        ev(11, 2, "00:21:00.000", 66, "Bad Behaviour", "A", bad_behaviour={"card": {"name": "Yellow Card"}}),
        ev(12, 5, "00:01:00.000", 120, "Shot", "A", **tir(0.78, but=True, genre="Penalty"))]


def tables():
    e = pd.DataFrame([{"match_id": 1, **x} for x in statsbomb.reduire(BRUT)]).sort_values(["match_id", "periode", "temps", "ordre"], ignore_index=True)
    m = pd.DataFrame({"match_id": [1], "championnat": "X", "saison": 2015, "dom": "A", "ext": "B"})
    return e, m, statsbomb.en_tirs(e, m)


def test_ne_garde_que_l_utile():
    assert sorted(tables()[0]["genre"]) == ["Half End", "Own Goal For", "Rouge", "Shot", "Shot", "Shot"]


def test_ordre_des_mi_temps():
    t = tables()[2]
    assert t["minute"].tolist() == [10, 47, 46] and t["mi_temps"].tolist() == [1, 1, 2]
    assert panel.horloge(t).tolist() == [10, 44, 46]


def test_csc_au_profit_de_l_equipe_nommee_et_seance_exclue():
    t = tables()[2]
    assert t["camp_but"].tolist()[:2] == ["a", "h"] and t["camp"].iloc[0] == "h" and not t["est_tir"].iloc[0]
    assert len(t) == 3
