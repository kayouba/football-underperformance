"""Écrit RESULTATS.md, CRITIQUES.md et README.md à partir des fichiers de résultats : aucun chiffre tapé à la main."""

import json

import pandas as pd

from src import analyses, donnees
from src.figures import intervalle
from src.style import nombre

MODELES = donnees.RACINE / "src/modeles_texte"


def valeurs():
    """Tous les chiffres cités dans les textes, déjà mis en forme."""
    cfg = donnees.charger_config()
    lire = lambda n: json.loads((donnees.RACINE / cfg["sorties"][n]).read_text(encoding="utf-8"))
    r, rob, ch = lire("resultats"), lire("robustesse"), lire("championnats")
    h1, h2, h3, x, k = r["h1"], r["h2"], r["h3"], lire("exploratoire"), lire("controles")
    x16, dix_min = lire("attaques"), lire("risque")
    foulee, ouverture = x16["foulee"], x16["ouverture"]
    mille = lambda cle: nombre(1000 * (foulee[cle] if cle == "au hasard" else foulee[cle]["part"]), 1)
    pct = lambda x, d=0: nombre(100 * x, d) + "\u00a0%"
    part = lambda c: f"{pct(h3[c]['part'])} ({nombre(100 * h3[c]['bas'])} à {nombre(100 * h3[c]['haut'])})"
    var = rob["variantes"]
    autres = [n for n, v in var.items() if not n.startswith("H2") and analyses.verdict(v) != h1["verdict"]]
    assert autres == ["xG bruts"] and h1["fragile"] and h1["haut"] / analyses.BIAIS < analyses.LIMITE  # le texte le suppose
    simu = pd.read_csv(donnees.RACINE / cfg["sorties"]["simulations"]).query("vrai == 1")
    flou = simu.apply(analyses.verdict, axis=1).eq("Non concluant").groupby(simu["forme"]).mean()
    # Affirmations écrites en toutes lettres dans les modèles : on vérifie qu'elles restent vraies.
    cash = x["x1"]["avec domination"]
    assert cash["1 à 5 min"]["haut"] < 1 and x["x3"]["part_contre_cours"] > 1 / 3 and x["x10"]["bas"] < h1["rr"] < x["x10"]["haut"]
    assert all(x["x2"][n]["ecart_bas"] < 0 < x["x2"][n]["ecart_haut"] for n in ("marque", "encaisse", "personne"))
    dix, fausse = x["x3"]["dix_minutes"], [c["part_aussi_haut"] for c in k["x15"]["corrige"].values()]
    assert k["x11"]["mondes"]["match 1.1"]["part"] == 0 and max(c["haut"] for c in k["x11"]["corrige"].values()) < analyses.LIMITE
    assert dix["rr_domine"]["haut"] < 1 and k["x14"]["haut"] < 1 and min(fausse) > 0.05
    assert 1 < dix_min["haut"] - dix_min["sans"] < 2 and round(foulee["rapport"]["rr"]) == 2 and foulee["rapport"]["bas"] > 1
    assert x16["h1"]["avortees"]["bas"] < 1 < x16["h1"]["avortees"]["haut"] and foulee["sans tir"]["haut"] < foulee["au hasard"]
    assert h1["bas"] < 1 / analyses.LIMITE and h1["haut"] < analyses.LIMITE  # le doute porte sur l'effet protecteur
    bas, haut = (f(ch, key=lambda n: ch[n]["rr"]) for f in (min, max))
    s = cfg["saisons"]["confirmation"]
    return {
        "Verdict": h1["verdict"], "verdict": h1["verdict"].lower(), "verdict_corrige": h1["verdict_corrige"].lower(), "h1": intervalle(h1), "h1_rr": nombre(h1["rr"], 2),
        "sur100_sans": nombre(dix_min["sans"]), "sur100_avec": nombre(dix_min["avec"]), "contre_n": nombre(100 * x["x3"]["part_contre_cours"]),
        "h3_marque_n": nombre(100 * h3["marque"]["part"]), "h3_encaisse_n": nombre(100 * h3["encaisse"]["part"]),
        "sans_tir": pct(x16["invisibles"]["part_sans_tir"], 1), "avortees": intervalle(x16["h1"]["avortees"]),
        "foulee_sans": mille("sans tir"), "foulee_tir": mille("tir sans but"), "foulee_hasard": mille("au hasard"),
        "foulee_rr": f"{nombre(foulee['rapport']['rr'], 1)} ({nombre(foulee['rapport']['bas'], 1)} à {nombre(foulee['rapport']['haut'], 1)})",
        "foulee_n": nombre(foulee["rapport"]["rr"]), "foulee_mille": nombre(1000 * foulee["sans tir"]["part"]),
        "ouv_tirs": ouverture["favori"]["tirs_avant"], "ouv_but1": ouverture["minutes_buts"][0], "ouv_but2": ouverture["minutes_buts"][1],
        "h1_bas3": nombre(h1["bas"], 3), "h1_haut3": nombre(h1["haut"], 3), "limite_bas3": nombre(1 / analyses.LIMITE, 3), "limite": pct(analyses.LIMITE - 1),
        "rare": pct(sum(t["minutes"] for t in r["h1_tranches"] if t["tranche"] in ("1 à 1,5", "plus de 1,5")) / h1["lignes"], 1),
        "matchs": nombre(h1["matchs"]), "p": nombre(h1["p"], 2), "buts": nombre(h1["buts"]),
        "h2": intervalle(h2), "h2_ratee": pct(h2["taux_ratee"], 1), "h2_marquee": pct(h2["taux_marquee"], 1), "h2_matchs": nombre(h2["matchs"]),
        "h2_corrige": intervalle(rob["hors_protocole_h2"]), "arret": nombre(rob["hors_protocole_h2"]["arret_median_s"]),
        "h3_marque": part("marque"), "h3_encaisse": part("encaisse"), "h3_personne": part("personne"), "h3_matchs": nombre(h3["matchs"]),
        "h3_marque_part": pct(h3["marque"]["part"]), "h3_encaisse_part": pct(h3["encaisse"]["part"]),
        "sans_domination": nombre(var["Sans contrôle de domination"]["rr"], 2), "xg_bruts": intervalle(var["xG bruts"]),
        "us15": nombre(rob["statsbomb"]["Understat"]["rr"], 2), "sb15": nombre(rob["statsbomb"]["StatsBomb"]["rr"], 2),
        "rouges": nombre(rob["statsbomb"]["StatsBomb, expulsions contrôlées"]["rr"], 2), "communs": nombre(rob["matchs_communs"]),
        "tournois": intervalle(rob["tournois"]), "tournois_matchs": rob["tournois"]["matchs"],
        "ch_bas": f"{nombre(ch[bas]['rr'], 2)} ({bas})", "ch_haut": f"{nombre(ch[haut]['rr'], 2)} ({haut})",
        "cash": intervalle(cash["1 à 5 min"]), "cash_tard": intervalle(cash["11 à 15 min"]),
        "att_marque": pct(x["x2"]["marque"]["attendu"]), "att_encaisse": pct(x["x2"]["encaisse"]["attendu"]),
        "contre_cours": pct(x["x3"]["part_contre_cours"]), "cours_domine": pct(dix["domine_encaisse"], 1), "cours_equilibre": pct(dix["equilibre"], 1),
        "contre_but": intervalle(x["x4"]["rr_but"]), "additionnel": intervalle(x["x5"]),
        "fenetres": f"{nombre(x['x6']['rr'], 2)} ({nombre(x['x6']['bas'], 2)} à {nombre(x['x6']['haut'], 3)})",
        "zero": intervalle(x["x7"]["à 0-0"]), "nouveaux": intervalle(x["x10"]), "nouveaux_matchs": x["x10"]["matchs"],
        "simu_bas": nombre(100 * flou["match"]), "simu_haut": pct(flou["periode"]), "stabilite_p": nombre(x["x8_test"]["p"], 2),
        "mondes_110": k["x11"]["mondes"]["match 1.1"]["mondes"], "glissantes": intervalle(k["x15"]),
        "faux_bas": nombre(100 * min(fausse)), "faux_haut": pct(max(fausse)), "dix_saisons": intervalle(k["x14"]), "dix_saisons_matchs": nombre(k["x14"]["matchs"]),
        "periode": f"{s[0]}/{(s[0] + 1) % 100} à {s[-1]}/{(s[-1] + 1) % 100}"}


def generer():
    """Texte final de chaque document : le modèle, où chaque {{nom}} est remplacé par sa valeur."""
    textes = {}
    for nom in ("RESULTATS.md", "CRITIQUES.md", "README.md"):
        t = (MODELES / nom).read_text(encoding="utf-8")
        for cle, v in valeurs().items():
            t = t.replace("{{" + cle + "}}", str(v))
        assert "{{" not in t, f"valeur inconnue dans {nom}"
        textes[nom] = t
    return textes


if __name__ == "__main__":
    for nom, texte in generer().items():
        (donnees.RACINE / nom).write_text(texte, encoding="utf-8")
