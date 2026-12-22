"""Tests des attaques sans tir (X16)."""

import pandas as pd

from src import attaques


def ev(i, possession, genre, equipe="A", de=(90, 40), vers=(110, 40), issue=None, seconde=0, but=False, a_qui=None):
    e = {"index": i, "possession": possession, "period": 1, "minute": 10, "timestamp": f"00:10:{seconde:02d}.000", "type": {"name": genre},
         "team": {"name": equipe}, "possession_team": {"name": a_qui or equipe}, "location": list(de)}
    if genre == "Pass":
        e["pass"] = {"end_location": list(vers), **({"outcome": {"name": issue}} if issue else {})}
    if genre == "Carry":
        e["carry"] = {"end_location": list(vers)}
    if genre == "Shot":
        e["shot"] = {"type": {"name": "Open Play"}, "outcome": {"name": "Goal" if but else "Saved"}}
    return e


def test_une_attaque_par_possession_et_sa_fin():
    a = pd.DataFrame(attaques.attaques_du_match([
        ev(1, 1, "Pass", issue="Incomplete"),                       # dernière passe ratée
        ev(2, 2, "Pass", issue="Pass Offside"),                     # hors-jeu
        ev(3, 3, "Carry"), ev(4, 3, "Shot"),                        # entre et tire
        ev(5, 4, "Pass", vers=(90, 40)),                            # n'atteint pas la surface : pas dangereux
        ev(6, 5, "Pass", equipe="B", a_qui="A")]))                  # l'adversaire touche le ballon : ignoré
    assert a["possession"].tolist() == [1, 2, 3] and a["tir"].tolist() == [False, False, True]
    assert a["fin"].tolist() == ["passe ratée", "hors-jeu", "tir"]


def test_punition_dans_la_foulee():
    a = pd.DataFrame(attaques.attaques_du_match([ev(1, 1, "Pass", issue="Incomplete", seconde=5), ev(2, 3, "Pass", issue="Out", seconde=50)], 7))
    t = pd.DataFrame({"match_id": 7, "periode": 1, "temps": ["00:10:20.000"], "camp_but": "a", "but": True})
    r = attaques.dans_la_foulee(a, t, pd.DataFrame({"match_id": [7], "dom": ["A"]}))
    assert r["sans tir"]["punies"] == 1 and r["sans tir"]["attaques"] == 2
