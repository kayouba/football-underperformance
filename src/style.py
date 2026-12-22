"""Style unique des figures (palette du brief)."""

import matplotlib.pyplot as plt
from matplotlib import font_manager

from src.donnees import RACINE

PAPIER = {"fond": "#F4F1EA", "texte": "#12161C", "discret": "#5B6370", "grille": "#D6D0C4",
          "accent": "#C2410C", "compare": "#1F6FD1", "contexte": "#7A828E"}


def axe(largeur=9, hauteur=4.5, theme=PAPIER):
    """Crée une figure à un axe : fond uni, grille horizontale fine, cadre effacé."""
    fig, ax = plt.subplots(figsize=(largeur, hauteur), facecolor=theme["fond"], layout="constrained")
    ax.set_facecolor(theme["fond"])
    ax.grid(axis="y", color=theme["grille"], linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=theme["discret"], length=0)
    return fig, ax


def titrer(ax, titre, sous_titre, theme=PAPIER):
    """Titre = la conclusion ; sous-titre = ce qui est mesuré."""
    ax.set_title(f"{titre}\n", loc="left", color=theme["texte"], fontsize=13, fontweight="bold")
    ax.text(0, 1.02, sous_titre, transform=ax.transAxes, color=theme["discret"], fontsize=9.5)


# --- Figures publiables (notebook 06) ---

NUIT = {"fond": "#0E1116", "texte": "#F2EFE8", "discret": "#9AA1AB", "grille": "#2A323D",
        "accent": "#FF6B2C", "compare": "#4DA3FF", "contexte": "#6B7380"}
MARQUE = ""  # nom du média, pas encore choisi : rien ne s'affiche tant que c'est vide
LOGO_STATSBOMB = RACINE / "assets/logos/statsbomb.png"
DPI = 200
# largeur et hauteur en pixels, thème, taille du texte de base (points)
FORMATS = {"x": (1600, 900, NUIT, 9.5), "instagram": (1080, 1350, NUIT, 9), "substack": (1600, 1000, PAPIER, 9.5)}
TITRE, TEXTE, MONO = "Instrument Serif", "Inter", "IBM Plex Mono"


def charger_polices():
    """Rend les trois polices du projet disponibles dans matplotlib."""
    for chemin in sorted((RACINE / "assets/polices").glob("*.ttf")):
        font_manager.fontManager.addfont(chemin)
    plt.rcParams["font.family"] = TEXTE


def nombre(x, decimales=0):
    """Écrit un nombre à la française : 12 605 ou 0,96."""
    return f"{x:,.{decimales}f}".replace(",", "\u00a0").replace(".", ",")


def _couper(fig, texte, largeur, **style):
    """Coupe un texte en lignes qui tiennent dans la largeur donnée (fraction de la figure)."""
    essai, lignes = fig.text(0, 0, "", **style), [""]
    for mot in texte.split(" "):
        essai.set_text(f"{lignes[-1]} {mot}".strip())
        if essai.get_window_extent(fig.canvas.get_renderer()).width > largeur * fig.bbox.width:
            lignes.append(mot)
        else:
            lignes[-1] = essai.get_text()
    essai.remove()
    return "\n".join(lignes)


def _ecrire(fig, haut, texte, **style):
    """Écrit un texte coupé à la bonne largeur et renvoie la hauteur de son bord bas."""
    t = fig.text(0.05, haut, _couper(fig, texte, 0.9, **style), va="top", **style)
    return t.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height


def cadre(format_, titre, sous_titre, source, note="", gauche=0.05, logo=False, libre=False):
    """Prépare une figure publiable : titre, sous-titre, note, pied. Renvoie la figure, l'axe, le thème et la taille du texte.

    Avec libre=True, renvoie à la place de l'axe la zone vide (x, y, largeur, hauteur), à composer soi-même."""
    l, h, theme, taille = FORMATS[format_]
    fig = plt.figure(figsize=(l / DPI, h / DPI), dpi=DPI, facecolor=theme["fond"])
    bas = _ecrire(fig, 0.955, titre, family=TITRE, fontsize=taille * 2.35, color=theme["texte"], linespacing=1.02)
    bas = _ecrire(fig, bas - 0.02, sous_titre, fontsize=taille, color=theme["discret"], linespacing=1.4)
    pied = dict(family=MONO, fontsize=taille * 0.68, color=theme["discret"], linespacing=1.5)
    droite = fig.text(0.95, 0.035, MARQUE, ha="right", va="bottom", **pied)
    if logo and LOGO_STATSBOMB.exists():
        image = plt.imread(LOGO_STATSBOMB)
        haut = 0.2 * l * image.shape[0] / image.shape[1] / h
        # Le logo n'est jamais recoloré : sur fond nuit, il est posé sur une plaque claire.
        plaque = fig.add_axes([0.72, 0.025, 0.23, haut + 0.05], facecolor=PAPIER["fond"], xticks=[], yticks=[])
        plaque.spines[:].set_visible(False)
        zone = fig.add_axes([0.735, 0.05, 0.2, haut])
        zone.imshow(image, aspect="auto", interpolation="antialiased")
        zone.axis("off")
        droite.set_position((0.95, haut + 0.09))
    t = fig.text(0.05, 0.035, _couper(fig, source, 0.65 if logo or MARQUE else 0.9, **pied), va="bottom", **pied)
    sol = t.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height + 0.03
    if note:
        style_note = dict(fontsize=taille * 0.88, color=theme["texte"], linespacing=1.45)
        n = fig.text(0.05, sol, _couper(fig, note, 0.9, **style_note), va="bottom", **style_note)
        sol = n.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height + 0.03
    if libre:
        return fig, (0.05, sol, 0.9, bas - 0.045 - sol), theme, taille
    marge = 3.6 * taille / 72 * DPI / h  # place des graduations et du nom de l'axe
    ax = fig.add_axes([gauche, sol + marge, 0.95 - gauche, bas - 0.05 - sol - marge], facecolor=theme["fond"])
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=theme["discret"], length=0, labelsize=taille * 0.85, pad=6)
    ax.xaxis.label.set(color=theme["discret"], fontsize=taille * 0.85)
    for etiquette in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        etiquette.set_family(MONO)
    return fig, ax, theme, taille


def enregistrer(fig, nom, format_, dossier, logo=False):
    """Exporte aux dimensions exactes. Sans le logo exigé par StatsBomb, le nom du fichier le signale."""
    manque = "_SANS_LOGO" if logo and not LOGO_STATSBOMB.exists() else ""
    chemin = dossier / f"v2_{nom}_{format_}{manque}.png"
    fig.savefig(chemin, dpi=DPI, facecolor=fig.get_facecolor())
    return chemin
