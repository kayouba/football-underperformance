"""Les textes publiés doivent correspondre aux derniers résultats."""

from src import donnees, rapport


def test_textes_a_jour():
    for nom, texte in rapport.generer().items():
        assert (donnees.RACINE / nom).read_text(encoding="utf-8") == texte, f"relancer python -m src.rapport ({nom})"
