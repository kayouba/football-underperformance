"""Les cinq figures publiables. Chaque fonction dessine une figure dans un format donné."""

import numpy as np
from matplotlib.ticker import FuncFormatter

from src import style
from src.analyses import LIMITE
from src.style import nombre

UNDERSTAT = "Source : Understat, via worldfootballR_data"
VIRGULE = FuncFormatter(lambda v, _: nombre(v, 2))


def intervalle(r):
    """Écrit un effet et son intervalle : 0,96 (0,91 à 1,02)."""
    return f"{nombre(r['rr'], 2)} ({nombre(r['bas'], 2)} à {nombre(r['haut'], 2)})"


def _zone(ax, t):
    """Zone « trop petit pour compter » et ligne « aucun effet »."""
    ax.axvspan(1 / LIMITE, LIMITE, color=t["grille"], alpha=0.55, lw=0)
    ax.axvline(1, color=t["discret"], lw=1)


def _barre(ax, r, y, couleur, epais=2.2, taille=7):
    """Un point et son intervalle à 95 %."""
    ax.plot([r["bas"], r["haut"]], [y, y], color=couleur, lw=epais, solid_capstyle="round")
    ax.plot(r["rr"], y, "o", ms=taille, color=couleur)


def resultat_principal(f, h1, periode):
    """Figure 1 : l'effet, son intervalle et la zone qui ne compte pas."""
    hausse = f"{LIMITE - 1:.0%}".replace("%", " %")
    fig, ax, t, s = style.cadre(
        f, "Gâcher des occasions n'augmente pas nettement le risque d'encaisser",
        "Risque relatif d'encaisser à chaque minute, pour +1 xG créé sans marquer depuis le dernier but. À score, minute, force et domination comparables.",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(h1['matchs'])} matchs · intervalle à 95 %",
        f"Une hausse de {hausse} ou plus est exclue. Selon la règle fixée d'avance : {h1['verdict'].lower()}, un petit effet inverse reste possible.")
    _zone(ax, t)
    _barre(ax, h1, 0, t["accent"], 4, 13)
    ax.text(h1["rr"], 0.26, nombre(h1["rr"], 2), ha="center", va="bottom", fontsize=s * 2.4, family=style.TITRE, color=t["texte"])
    ax.text(h1["rr"], -0.24, f"{nombre(h1['bas'], 2)} à {nombre(h1['haut'], 2)}", ha="center", va="top", fontsize=s * 0.9, color=t["texte"])
    ax.text((1 + LIMITE) / 2, -0.86, "trop petit\npour compter", ha="center", va="center", fontsize=s * 0.82, color=t["discret"])
    ax.text(0.855, 0.86, "← moins de\nbuts encaissés", ha="center", va="center", fontsize=s * 0.82, color=t["discret"])
    ax.text(1.15, 0.86, "l'adage →", ha="center", va="center", fontsize=s * 0.82, color=t["discret"])
    ax.set(xlim=(0.8, 1.2), ylim=(-1.1, 1.1), yticks=[], xticks=[1 / LIMITE, 1, LIMITE])
    ax.xaxis.set_major_formatter(VIRGULE)
    ax.set_xlabel("Risque relatif (1 = aucun effet)", labelpad=8)
    return fig


def par_tranche(f, tranches, h1, periode):
    """Figure 2 : le risque selon les xG gâchés, avec sa bande d'incertitude."""
    fig, ax, t, s = style.cadre(
        f, "Le risque d'encaisser ne monte pas avec les xG gâchés",
        "Risque relatif d'encaisser à chaque minute, selon les xG créés sans marquer depuis le dernier but. Référence : zéro.",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(h1['matchs'])} matchs · bande : intervalle à 95 %",
        "Au-delà de 1,5 xG gâché, les cas sont rares : l'incertitude est large.", gauche=0.1)
    x = tranches["gache_moyen"].to_numpy()
    ax.axhline(1, color=t["discret"], lw=1)
    ax.fill_between(x, tranches["bas"], tranches["haut"], color=t["accent"], alpha=0.2, lw=0)
    ax.plot(x, tranches["rr"], "-o", color=t["accent"], lw=2, ms=6)
    for xi, r in zip(x, tranches["rr"]):
        ax.annotate(nombre(r, 2), (xi, r), (0, -8), textcoords="offset points", ha="center", va="top", fontsize=s * 0.88, color=t["texte"])
    ax.text(x[1], 1.008, "même risque que sans rien gâcher", ha="left", va="bottom", fontsize=s * 0.8, color=t["discret"])
    ax.grid(axis="y", color=t["grille"], lw=0.7)
    ax.set_axisbelow(True)
    ax.set(xlim=(0, x[-1] * 1.04), ylim=(0.78, 1.22), xticks=[0, 0.5, 1, 1.5], yticks=[0.8, 0.9, 1, 1.1, 1.2])
    ax.yaxis.set_major_formatter(VIRGULE)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nombre(v, 1)))
    ax.set_xlabel("xG gâchés (moyenne de chaque tranche)", labelpad=8)
    return fig


def _barres(ax, t, s, noms, parts, couleurs, details, marge):
    """Barres horizontales étiquetées directement, à partir de zéro."""
    y = np.arange(len(noms))[::-1]
    ax.barh(y, parts, height=0.42, color=couleurs)
    for yi, nom, part, detail in zip(y, noms, parts, details):
        ax.text(0, yi + 0.3, nom, va="bottom", fontsize=s * 0.98, color=t["texte"])
        ax.text(part + marge, yi, detail, va="center", fontsize=s * 0.98, color=t["texte"])
    ax.set(ylim=(-0.4, len(noms) - 0.3), yticks=[], xticks=[])


def grosse_occasion(f, h2, periode):
    """Figure 3 : encaisse-t-on plus après une grosse occasion ratée ou marquée ?"""
    fig, ax, t, s = style.cadre(
        f, "On encaisse un peu plus après une grosse occasion ratée qu'après une marquée",
        "Part des équipes qui encaissent dans les 10 minutes suivantes. Grosse occasion : tir à 0,3 xG ou plus, hors penalty.",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(h2['matchs'])} matchs · intervalle à 95 %",
        f"À contexte égal, le risque est multiplié par {intervalle(h2)}. Cela ne prouve pas l'adage : après un but, le jeu s'arrête, "
        "et l'adversaire a moins de temps pour marquer.")
    details = [f"{nombre(100 * h2[f'taux_{c}'], 1)} %  ·  {nombre(h2[f'n_{c}'])} cas" for c in ("ratee", "marquee")]
    _barres(ax, t, s, ["Après une occasion ratée", "Après une occasion marquée"], [h2["taux_ratee"], h2["taux_marquee"]],
            [t["accent"], t["compare"]], details, 0.002)
    ax.set_xlim(0, 0.18 if f != "instagram" else 0.2)
    return fig


def heure_de_jeu(f, h3, periode):
    """Figure 4 : à 0-0 à l'heure de jeu, qui marque ensuite ?"""
    fig, ax, t, s = style.cadre(
        f, "À 0-0 à l'heure de jeu, l'équipe qui a le plus créé marque plus souvent qu'elle n'encaisse",
        "But suivant avant la 90e minute, quand une équipe a créé au moins 0,5 xG de plus que l'autre.",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(h3['matchs'])} matchs · intervalle à 95 %",
        "Chiffre descriptif : l'équipe qui crée plus est souvent aussi la plus forte.")
    cles = ("marque", "encaisse", "personne")
    details = [f"{h3[c]['part'] * 100:.0f} %  ({h3[c]['bas'] * 100:.0f} à {h3[c]['haut'] * 100:.0f})" for c in cles]
    _barres(ax, t, s, ["Elle marque le but suivant", "Elle encaisse le but suivant", "Plus aucun but"], [h3[c]["part"] for c in cles],
            [t["accent"], t["compare"], t["contexte"]], details, 0.006)
    ax.set_xlim(0, 0.52 if f != "instagram" else 0.6)
    return fig


def par_championnat(f, titre, groupes, periode, effectifs):
    """Figure 5 : l'effet par championnat, puis avec StatsBomb. groupes = liste de {ligne: effet}, séparés par un espace."""
    fig, ax, t, s = style.cadre(
        f, titre, "Risque relatif d'encaisser pour +1 xG gâché. Zone grisée : trop petit pour compter.",
        f"Sources : Understat, via worldfootballR_data ; StatsBomb Open Data. Calculs séparés · {periode} : {effectifs['principal']} matchs · "
        f"2015/16 : {effectifs['communs']} · tournois : {effectifs['tournois']}, sans contrôle de force · intervalle à 95 %",
        gauche=0.27 if f != "instagram" else 0.36, logo=True)
    _zone(ax, t)
    x0 = -(ax.get_position().x0 - 0.05) / ax.get_position().width  # aligne les noms sur la marge de gauche
    y = 0
    for lignes in groupes:
        for nom, r in lignes.items():
            sb = nom.startswith("StatsBomb")
            _barre(ax, r, y, t["accent"] if nom == "Ensemble" else t["compare"] if sb else t["contexte"])
            ax.text(x0, y, nom, transform=ax.get_yaxis_transform(), va="center", fontsize=s * 0.92, color=t["texte"])
            ax.text(1.0, y, nombre(r["rr"], 2), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=s * 0.88, color=t["texte"])
            y -= 1
        y -= 0.5
    ax.set_xscale("log")
    ax.set(xlim=(0.64, 2.6), ylim=(y + 0.9, 0.6), yticks=[])
    ax.set_xticks([0.7, 1, 1.4, 1.8])
    ax.set_xticks([], minor=True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: nombre(v, 1)))
    ax.set_xlabel("Risque relatif (échelle logarithmique)", labelpad=6)
    return fig
