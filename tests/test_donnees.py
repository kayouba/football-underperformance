"""Tests du nettoyage Understat sur de petits matchs inventés."""

import pandas as pd
import pytest

from src import donnees

INFOS = {"league": "La_liga", "season": 2020.0, "date": "2020-09-12 19:00:00", "home_team": "A", "away_team": "B",
         "situation": "OpenPlay", "player": "X"}


def brut(lignes, buts=(0, 0), match_id=1.0):
    """Fabrique un match : lignes = (id, minute, camp, résultat, xG)."""
    t = pd.DataFrame(lignes, columns=["id", "minute", "h_a", "result", "xG"]).assign(**INFOS, home_away=None)
    return t.assign(match_id=match_id, home_goals=float(buts[0]), away_goals=float(buts[1]))


def test_but_contre_son_camp_credite_a_l_adversaire():
    t = donnees.nettoyer(brut([(1, 10, "h", "OwnGoal", 0.0), (2, 20, "h", "Goal", 0.3)], buts=(1, 1)))
    m = donnees.table_matchs(t).iloc[0]
    assert (m.recon_dom, m.recon_ext) == (1, 1)
    assert (m.tirs_dom, m.tirs_ext) == (1, 0)
    assert donnees.ecarts_score(donnees.table_matchs(t)).empty


def test_score_faux_detecte():
    t = donnees.nettoyer(brut([(1, 10, "h", "Goal", 0.3)], buts=(2, 0)))
    assert len(donnees.ecarts_score(donnees.table_matchs(t))) == 1


def test_camp_lu_dans_home_away_si_h_a_est_vide():
    b = brut([(1, 10, None, "SavedShot", 0.1)]).assign(home_away="a")
    assert donnees.nettoyer(b)["camp"].tolist() == ["a"]


def test_noms_de_championnat_harmonises():
    b = pd.concat([brut([(1, 1, "h", "Goal", 0.1)]), brut([(2, 1, "h", "Goal", 0.1)]).assign(league="La liga")])
    assert donnees.nettoyer(b)["championnat"].nunique() == 1


def test_mi_temps_certaine_quand_la_minute_recule():
    lignes = [(3, 45, "h", "SavedShot", 0.1), (1, 44, "h", "SavedShot", 0.1), (2, 47, "a", "SavedShot", 0.1)]
    t = donnees.ajouter_mi_temps(donnees.nettoyer(brut(lignes)), [45, 52])
    assert t["minute"].tolist() == [44, 47, 45]
    assert t["mi_temps"].tolist() == [1, 1, 2]
    assert t["mi_temps_sure"].all()


def test_mi_temps_incertaine_sans_recul():
    lignes = [(1, 44, "h", "SavedShot", 0.1), (2, 47, "a", "SavedShot", 0.1), (3, 70, "h", "SavedShot", 0.1)]
    t = donnees.ajouter_mi_temps(donnees.nettoyer(brut(lignes)), [45, 52])
    assert t["mi_temps_sure"].tolist() == [True, False, True]


def test_match_sans_xg_detecte():
    t = donnees.nettoyer(pd.concat([brut([(1, 5, "h", "Goal", 0.0)]), brut([(2, 5, "h", "Goal", 0.2)], match_id=2.0)]))
    assert donnees.matchs_sans_xg(t) == [1]


def test_calibration_exclut_penalties_et_csc():
    b = brut([(1, 5, "h", "Goal", 0.5), (2, 6, "h", "OwnGoal", 0.0), (3, 7, "h", "Goal", 0.76)])
    b.loc[2, "situation"] = "Penalty"
    r = donnees.calibration(donnees.nettoyer(b), "saison").iloc[0]
    assert (r.tirs, r.buts, r.ratio) == (1, 1, 2.0)


def test_fichier_modifie_refuse(tmp_path):
    (tmp_path / "x.rds").write_bytes(b"autre contenu")
    with pytest.raises(ValueError):
        donnees.telecharger({"dossier": str(tmp_path), "url": "", "fichiers": {"x.rds": "0"}})
