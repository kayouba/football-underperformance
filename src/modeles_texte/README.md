# « Si tu ne marques pas, tu encaisses » : vrai ou faux ?

Une équipe qui crée des occasions sans marquer devient-elle plus vulnérable ? Test sur **{{matchs}} matchs** des cinq grands championnats, de {{periode}}.

**Réponse courte : on n'en voit pas la trace.** Pour chaque xG gâché, le risque d'encaisser est multiplié par **{{h1}}**. Notre méthode exclut une hausse de {{limite}} ou plus ; une autre façon de compter la place tout juste à la limite. Selon la règle fixée d'avance, le verdict officiel est « {{verdict}} », car un petit effet inverse reste possible.

![Occasions gâchées ou pas, le risque d'encaisser est presque le même](outputs/figures/v2_1_meme_risque_substack.png)

## Et le but contre le cours du jeu ?

Il existe : quand une équipe domine nettement, {{contre_cours}} des buts sont marqués par l'autre. Mais celle-ci marque moins souvent que dans un match équilibré : dominer n'expose pas plus.

![Quand une équipe domine, plus d'un but sur trois est pour l'autre](outputs/figures/v2_4_cours_du_jeu_substack.png)

La synthèse complète est dans **[RESULTATS.md](RESULTATS.md)**.

## Pourquoi on peut s'y fier

- **Protocole écrit avant les résultats** : hypothèses, modèle, seuils et règle de verdict sont dans [PROTOCOLE.md](PROTOCOLE.md).
- **Saisons séparées** : 2014/15 à 2016/17 pour choisir la méthode, {{periode}} pour le verdict.
- **Méthode testée sur des matchs simulés**, sans effet puis avec un effet connu. Aucun des {{mondes_110}} mondes simulés avec un effet de 1,10 ne donne un chiffre aussi bas que le nôtre.
- **Limites publiées** : les six variantes prévues, et ce qui reste fragile.

## Comment ça marche

Pour chaque équipe et chaque minute, on compte les xG créés sans marquer depuis le dernier but, puis on regarde si elle encaisse à cette minute. On compare à score, minute, force des équipes et domination du jour comparables (régression de Poisson, erreurs groupées par match).

| Notebook | Contenu |
| --- | --- |
| [01_donnees](notebooks/01_donnees.ipynb) | Collecte et contrôles qualité |
| [02_exploration](notebooks/02_exploration.ipynb) | xG, buts, calibration, premières saisons |
| [03_protocole](notebooks/03_protocole.ipynb) | Choix de méthode et simulations |
| [04_resultats](notebooks/04_resultats.ipynb) | Les trois tests et le verdict |
| [05_robustesse](notebooks/05_robustesse.ipynb) | Variantes, puis contrôle avec StatsBomb |
| [06_figures](notebooks/06_figures.ipynb) | Les cinq figures |
| [07_critiques](notebooks/07_critiques.ipynb) | Réponses aux critiques : but « cash », cours du jeu, contres, saison 2024/25 |
| [08_controles](notebooks/08_controles.ipynb) | Les réponses du notebook 07 passées à l'épreuve des matchs simulés |

Le code commun est dans `src/`, ses tests dans `tests/`, les réglages dans `config.yaml`.

## Reproduire

Il faut Python 3.12.

```bash
git clone https://github.com/kayouba/football-underperformance.git
cd football-underperformance
python3.12 -m venv .venv-v2
source .venv-v2/bin/activate
pip install -r requirements.txt
python -m pytest tests
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

La dernière commande exécute les notebooks de 01 à 08, dans l'ordre. Pour les lire ou les lancer un par un, ouvrir `notebooks/` dans VS Code. Les données sont téléchargées au premier passage : environ 10 Mo pour Understat, et 6 Go lus en flux pour StatsBomb (notebook 05, plus 400 Mo pour le 07). Les simulations des notebooks 03 et 08 sont déjà enregistrées ; les refaire prend environ une heure. Si un résultat change, relancer le notebook 06 après le 07 et le 08 : il lit leurs chiffres.

## Données et droits

- **Understat**, via [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data). Pas de licence claire : les données brutes ne sont pas republiées ici.
- **[StatsBomb Open Data](https://github.com/statsbomb/open-data)**, pour les contrôles des notebooks 05 et 07 et la figure 5. Usage non commercial, selon leur [licence](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf). Les analyses et conclusions sont les nôtres, pas celles de StatsBomb.

  <a href="https://github.com/statsbomb/open-data"><img src="assets/logos/statsbomb_fond_clair.png" alt="Logo Hudl StatsBomb" width="220"></a>
- **Polices** : Instrument Serif, Inter et IBM Plex Mono, sous licence OFL (`assets/polices/`).

## La première version

Une v1 de ce projet concluait à un « mythe ». Elle avait des défauts de données et de méthode, listés dans [RESULTATS.md](RESULTATS.md). Elle reste consultable avec le tag `v1`.

## À propos

**Kayou Ba**, Data Analyst / Data Scientist. Master MIAGE, Université de Bordeaux.
[Portfolio](https://kayouba.pro) · [GitHub](https://github.com/kayouba) · [LinkedIn](https://www.linkedin.com/in/kayouba/)
