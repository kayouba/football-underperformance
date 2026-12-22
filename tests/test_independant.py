"""La table équipe × minute, recalculée action par action avec une boucle naïve qui n'utilise pas `src.panel`."""

import numpy as np
import pandas as pd
import pytest

from src import donnees, panel, simulation
from tests.test_simulation import monde

COLONNES = ["gache", "gache_adv", "cree", "cree_adv", "tirs", "tirs_adv", "ecart", "depuis_but", "encaisse"]


def a_la_main(tirs, matchs):
    """Rejoue chaque match dans l'ordre des actions, comme on le ferait au stylo."""
    par_match, lignes = dict(list(tirs.sort_values("tir_id").groupby("match_id"))), {"h": [], "a": []}
    for mid in matchs["match_id"]:
        actions = [[] for _ in range(130)]
        for a in par_match[mid].itertuples() if mid in par_match else ():
            actions[min(a.minute, 44) if a.mi_temps == 1 else a.minute].append(a)
        (gache, cree, nb, score), dernier = ({"h": 0, "a": 0} for _ in range(4)), -1
        for t in range(90):
            for c, o in ("ha", "ah"):
                marque = any(a.but and a.camp_but == o for a in actions[t])
                lignes[c].append([gache[c], gache[o], cree[c], cree[o], nb[c], nb[o], score[c] - score[o], t - dernier, marque])
            for a in actions[t]:
                if a.est_tir and not a.penalty:
                    gache[a.camp] += a.xg_cal
                    cree[a.camp] += a.xg_cal
                    nb[a.camp] += a.xg_cal > 0
                if a.but:
                    score[a.camp_but] += 1
                    gache, dernier = {"h": 0, "a": 0}, t
    return np.array(lignes["h"] + lignes["a"], float)


def comparer(tirs, matchs):
    p = panel.construire(tirs, matchs)
    assert np.allclose(p[COLONNES].to_numpy(float), a_la_main(tirs, matchs), atol=1e-9)
    assert p["encaisse"].sum() > 0


def test_matchs_simules():
    w, i = monde(150), np.arange(150)
    m = w["matchs"].assign(dom=[f"club {k}" for k in i % 10], ext=[f"club {k}" for k in (i + 1 + i // 10 % 8) % 10])
    comparer(panel.recalibrer(simulation.simuler(w, np.random.default_rng(8))), m)


def test_vrais_matchs():
    sorties = donnees.charger_config()["sorties"]
    if not (donnees.RACINE / sorties["tirs"]).exists():
        pytest.skip("données absentes : lancer d'abord le notebook 01")
    filtre = [("saison", "==", 2021)]
    t, m = (pd.read_parquet(donnees.RACINE / sorties[n], filters=filtre) for n in ("tirs", "matchs"))
    comparer(panel.recalibrer(t), m.reset_index(drop=True))
