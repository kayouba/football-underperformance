"""Style unique des figures (palette du brief)."""

import matplotlib.pyplot as plt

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
