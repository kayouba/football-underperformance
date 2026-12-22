"""Les cinq figures publiables. Chaque fonction dessine une figure dans un format donné."""

import matplotlib.pyplot as plt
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


def _points(fig, zone, couleurs, colonnes):
    """Grille de 100 points, calée en haut à gauche de la zone. Renvoie la hauteur occupée."""
    x, y, l, h = zone
    lp, hp = fig.get_size_inches()
    lignes = 100 // colonnes
    pas = min(l * lp / colonnes, h * hp / lignes)
    ax = fig.add_axes([x, y + h - lignes * pas / hp, colonnes * pas / lp, lignes * pas / hp])
    ax.axis("off")
    k = np.arange(100)
    ax.scatter(k // lignes + 0.5, lignes - k % lignes - 0.5, s=(0.74 * pas * 72) ** 2, c=couleurs, lw=0)
    ax.set(xlim=(0, colonnes), ylim=(0, lignes))
    return lignes * pas / hp


def _gros_chiffre(fig, x, y, chiffre, texte, t, s, couleur=None, taille=4.2):
    """Un grand chiffre et sa légende à droite. (x, y) : coin en haut à gauche."""
    n = fig.text(x, y, chiffre, va="center", family=style.TITRE, fontsize=s * taille, color=couleur or t["texte"])
    droite = n.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width
    fig.text(droite + 0.018, y, texte, va="center", fontsize=s * 1.02, color=t["texte"], linespacing=1.35)


def meme_risque(f, risque, h1, periode):
    """Figure 1 : sur 100 équipes, combien encaissent dans les 10 minutes, avec ou sans xG gâché ?"""
    fig, (x, y, l, h), t, s = style.cadre(
        f, "Occasions gâchées ou pas, le risque d'encaisser est presque le même",
        "Chaque point est une équipe. En couleur : celles qui encaissent dans les 10 minutes suivantes.",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(h1['matchs'])} matchs · à contexte comparable · intervalle à 95 %",
        f"Valeurs exactes : {nombre(risque['sans'], 1)} et {nombre(risque['avec'], 1)} (entre {nombre(risque['bas'], 1)} et {nombre(risque['haut'], 1)}). "
        f"Le test prévu d'avance, minute par minute, donne un risque multiplié par {intervalle(h1)}.", libre=True)
    blocs = [(risque["sans"], "sur 100 encaissent\nquand elles n'ont rien gâché", t["compare"]),
             (risque["avec"], "sur 100 encaissent quand elles ont\ngâché l'équivalent d'un but (1 xG)", t["accent"])]
    debout = f == "instagram"
    for k, (v, texte, couleur) in enumerate(blocs):
        n = round(v)
        lb, hb = (l, h / 2 - 0.02) if debout else (l / 2 - 0.03, h)
        xb, yb = (x, y + (1 - k) * (h / 2 + 0.02)) if debout else (x + k * (l / 2 + 0.03), y)
        haut = 0.085 if debout else 0.15
        _gros_chiffre(fig, xb, yb + hb - haut / 2, str(n), texte, t, s, couleur)
        _points(fig, (xb, yb, lb, hb - haut - 0.02), [couleur] * n + [t["grille"]] * (100 - n), 20)
    return fig


def _repartition(f, titre, sous_titre, pied, note, parts, textes, couleurs):
    """Cent points répartis entre plusieurs issues, avec un grand chiffre par issue."""
    fig, (x, y, l, h), t, s = style.cadre(f, titre, sous_titre, pied, note, libre=True)
    n = [round(100 * v) for v in parts]
    assert sum(n) == 100
    teintes = [t[c] for c in couleurs]
    points = [c for c, k in zip(teintes, n) for _ in range(k)]
    if f == "instagram":
        haut = _points(fig, (x, y, l, h), points, 20)
        x0, y0, h0 = x, y, h - haut - 0.03
    else:
        haut = _points(fig, (x, y, l * 0.5, h), points, 10)
        x0, y0, h0 = x + haut * fig.get_figheight() / fig.get_figwidth() + 0.08, y + h - haut, haut
    for k, (v, texte, couleur) in enumerate(zip(n, textes, teintes)):
        _gros_chiffre(fig, x0, y0 + h0 * (1 - (k + 0.5) / len(n)), str(v), texte, t, s, couleur)
    return fig


def heure_de_jeu(f, h3, attendu, periode):
    """Figure 2 : à 0-0 à l'heure de jeu, que devient l'équipe qui a dominé ?"""
    cles = ("marque", "encaisse", "personne")
    marge = max(max(h3[c]["haut"] - h3[c]["part"], h3[c]["part"] - h3[c]["bas"]) for c in cles)
    return _repartition(
        f, "Dominer une heure sans marquer finit plus souvent bien que mal",
        "Sur 100 équipes à 0-0 à l'heure de jeu, qui ont créé nettement plus que l'adversaire (0,5 xG d'écart ou plus).",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(h3['matchs'])} matchs · marge : {np.ceil(100 * marge):.0f} points au plus",
        f"Rien d'anormal : des équipes de même force auraient fait {100 * attendu['marque']['attendu']:.0f}, {100 * attendu['encaisse']['attendu']:.0f} et "
        f"{100 * attendu['personne']['attendu']:.0f}. Ni punition, ni récompense.",
        [h3[c]["part"] for c in cles], ["marquent\nle but suivant", "encaissent\nle but suivant", "ne voient\nplus aucun but"], ["accent", "compare", "contexte"])


def cours_du_jeu(f, x3, periode):
    """Figure 4 : les buts marqués contre le cours du jeu."""
    return _repartition(
        f, "Quand une équipe domine, plus d'un but sur trois est pour l'autre",
        "Sur 100 buts marqués pendant qu'une équipe domine nettement (au moins 0,5 xG de plus en 15 minutes).",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · {nombre(sum(x3['sur_buts_pendant_siege'].values()))} buts, {nombre(x3['matchs'])} matchs · analyse exploratoire",
        f"Mais dominer n'expose pas plus : l'équipe qui subit marque {100 * x3['dix_minutes']['domine_encaisse']:.0f} fois sur 100 en 10 minutes, "
        f"contre {100 * x3['dix_minutes']['equilibre']:.0f} quand le match est équilibré.",
        [1 - x3["part_contre_cours"], x3["part_contre_cours"]], ["pour l'équipe\nqui domine", "pour l'équipe\nqui subit"], ["contexte", "accent"])


def trois_matchs(f, exemples, periode):
    """Figure 3 : trois vrais matchs, choisis par une règle, et leurs xG cumulés."""
    rates = [f"{e['favori']} a aussi raté un penalty ({m}e), non compté ici." for e in exemples for m in e["penalties_rates"]]
    fig, (x, y, l, h), t, s = style.cadre(
        f, "Trois dominations à 0-0, trois fins différentes",
        "Occasions créées au fil du match (xG cumulés, hors penalty). En couleur vive : l'équipe qui domine.",
        f"{UNDERSTAT} · 5 grands championnats, {periode} · xG recalibrés par saison",
        " ".join(["Choisis par une règle : le plus gros écart à 0-0 après 60 minutes, pour chaque fin possible.", *rates]), libre=True)
    debout = f == "instagram"
    sommet = 1.12 * max(e["courbes"][c][1][-1] for e in exemples for c in e["courbes"])
    legendes = {"marque": "Elle finit par marquer", "encaisse": "Elle se fait punir", "personne": "Rien ne rentre"}
    for k, e in enumerate(exemples):
        lb, hb = (l - 0.06, h / 3 - 0.012) if debout else (l / 3 - 0.065, h)
        xb, yb = (x, y + (2 - k) * h / 3 + 0.006) if debout else (x + k * (l / 3 + 0.012), y)
        ligne = s / 72 * style.DPI / fig.bbox.height  # hauteur d'une ligne de texte
        fig.text(xb, yb + hb, legendes[e["issue"]], va="top", family=style.TITRE, fontsize=s * 1.7, color=t["texte"])
        detail = f"{e['affiche']}{' · ' if debout else chr(10)}{e['date']} · domine : {e['favori']}"
        ou = dict(x=0.95, y=yb + hb - 0.55 * ligne, ha="right") if debout else dict(x=xb, y=yb + hb - 2.2 * ligne)
        fig.text(**ou, s=detail, va="top", fontsize=s * 0.84, color=t["discret"], linespacing=1.5)
        tete = (2.3 if debout else 5.6) * ligne
        ax = fig.add_axes([xb, yb + 1.5 * ligne, lb, hb - tete - 1.5 * ligne], facecolor=t["fond"])
        ax.spines[:].set_visible(False)
        ax.axvline(60, color=t["discret"], lw=0.8, ls=(0, (3, 3)))
        for camp, couleur in (("adversaire", t["contexte"]), ("favori", t["accent"])):
            minutes, xg = e["courbes"][camp]
            ax.step(minutes, xg, where="post", color=couleur, lw=2.2)
            ax.annotate(nombre(xg[-1], 1), (90, xg[-1]), (6, 0), textcoords="offset points", va="center", fontsize=s * 0.85, color=t["texte"], annotation_clip=False)
            buts = e["buts"][camp]
            for m, v in buts:
                ax.plot(m, v, "o", ms=8, color=couleur, mec=t["texte"], mew=1.3, clip_on=False, zorder=5)
            if buts:
                texte = ("But " if len(buts) == 1 else "Buts ") + " et ".join(f"{m}e" for m, _ in buts)
                ax.annotate(texte, buts[0], (-8, 9), textcoords="offset points", ha="right", fontsize=s * 0.82, color=t["texte"], bbox=dict(fc=t["fond"], ec="none", pad=1))
        ax.set(xlim=(0, 90), ylim=(-0.05, sommet), yticks=[])
        ax.set_xticks([0, 60, 90], ["0'", "60'", "90'"], family=style.MONO, fontsize=s * 0.75, color=t["discret"])
        ax.tick_params(length=0)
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
