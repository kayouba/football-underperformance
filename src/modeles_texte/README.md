# « Si tu ne marques pas, tu encaisses » : vrai ou faux ?

27 juin 2018. L'Allemagne, championne du monde en titre, joue sa qualification contre la Corée du Sud. Elle tire {{ouv_tirs}} fois sans marquer, puis encaisse à la {{ouv_but1}} et à la {{ouv_but2}}. Éliminée. L'adage semble écrit pour ce match.

Mais est-ce la règle, ou juste un match dont on se souvient ? On a vérifié sur **{{matchs}} matchs** des cinq grands championnats, de {{periode}}.

**L'histoire complète, en 8 minutes de lecture : [J'ai cherché la punition sur {{matchs}} matchs](https://tewkid.substack.com/p/jai-cherche-la-punition-sur-12-605).**

![Allemagne-Corée 2018, le match qui semble donner raison à l'adage](outputs/figures/v2_3_allemagne_coree_substack.png)

## En 30 secondes

**On ne voit pas de punition.** Sur 100 équipes qui n'ont rien gâché, environ {{sur100_sans}} encaissent dans les 10 minutes. Sur 100 équipes qui ont gâché l'équivalent d'un but, environ {{sur100_avec}}. Au plus haut de la marge d'erreur, cela ferait une à deux équipes de plus sur 100.

![Occasions gâchées ou pas, le risque d'encaisser est presque le même](outputs/figures/v2_1_meme_risque_substack.png)

## Sur le banc

Ce que cela change, et ne change pas, pour un entraîneur :

- **0-0 à l'heure de jeu, et vous dominez : pas de panique.** L'équipe qui a nettement plus créé marque le but suivant {{h3_marque_n}} fois sur 100 et l'encaisse {{h3_encaisse_n}} fois. C'est ce qu'on attend d'équipes de cette force, ni plus ni moins.
- **Le but contre le cours du jeu existe** : pendant une nette domination, {{contre_n}} buts sur 100 sont pour l'autre équipe. Mais dominer n'expose pas plus que jouer un match équilibré.
- **« Finissez vos actions » tient la route.** Une attaque perdue sans tirer est punie environ {{foulee_n}} fois plus souvent, dans les 30 secondes, qu'un tir sans but. Cela reste rare : {{foulee_mille}} fois sur 1 000.
- **Ce que l'étude ne dit pas** : s'il faut attaquer plus, ni combien de joueurs garder derrière. Le placement des joueurs n'est pas dans nos données.

![Six phrases du foot, face aux données](outputs/figures/v2_5_croyances_substack.png)

## Dans le moteur

**Les xG (buts attendus)** donnent à chaque tir sa chance d'être marqué : 0,5 xG, c'est une occasion qu'on marque une fois sur deux. Pour chaque équipe et chaque minute, on additionne les xG créés sans marquer depuis le dernier but, puis on regarde si elle encaisse à cette minute. On compare à score, minute, force des équipes et domination du jour comparables (régression de Poisson, erreurs groupées par match).

**Résultat du test principal** : pour 1 xG gâché de plus, le risque d'encaisser est multiplié par **{{h1}}**. Une hausse de {{limite}} ou plus est écartée. La catégorie prévue par notre règle est « {{verdict}} », parce qu'un petit effet *protecteur* n'est pas tout à fait exclu. L'explication complète est dans [RESULTATS.md](RESULTATS.md).

**Pourquoi s'y fier**

- **Règle écrite avant les résultats** : hypothèses, modèle et seuils sont dans [PROTOCOLE.md](PROTOCOLE.md).
- **Saisons séparées** : 2014/15 à 2016/17 pour choisir la méthode, {{periode}} pour le verdict.
- **Méthode testée sur des matchs simulés**, sans effet puis avec un effet connu.
- **Critiques publiées**, y compris celles qui nous donnent tort : [CRITIQUES.md](CRITIQUES.md).

**Ce que les xG ne voient pas.** Ils ne comptent que les tirs. Or, sur {{communs}} matchs, {{sans_tir}} des attaques dangereuses (celles qui entrent dans la surface ou tentent d'y faire une passe) finissent sans tir : dernière passe ratée, ballon perdu, hors-jeu. On les a comptées à part, et l'adage ne revient pas : pour 10 attaques sans tir de plus, le risque est multiplié par {{avortees}}. À prendre avec prudence, car il n'y a qu'une saison.

![Près de deux attaques dangereuses sur trois échappent aux xG](outputs/figures/v2_4_attaques_invisibles_substack.png)

## Ce que d'autres ont trouvé

Nous n'avons pas trouvé d'étude qui teste directement cet adage avec une marge d'erreur. Les plus proches :

- **La version italienne, « gol sbagliato, gol subito ».** [L'Ultimo Uomo](https://ultimouomo.com/possesso-palla-luoghi-comuni-statistiche) (2021) regarde les 5 minutes après une grosse occasion ratée en Serie A : on y encaisse plutôt moins que d'habitude. Même sens que nous, sans intervalle publié.
- **L'élan psychologique.** [Gauriot et Page](https://ideas.repec.org/a/eee/jeborg/v149y2018icp137-168.html) (2018) comparent des tirs sur le poteau qui rentrent ou non : aucun signe qu'un but juste avant la mi-temps change la suite.
- **Le passé d'un match change-t-il la suite ?** [Heuer et Rubner](https://arxiv.org/abs/1207.4471) (2012) posent la question sur une quarantaine de saisons de Bundesliga.
- **La couverture derrière l'attaque.** [Forcher et ses collègues](https://www.jssm.org/jssm-22-707.xml%3EFulltext) (2023), sur 153 matchs de Bundesliga : récupérer le ballon au plus vite est ce qui compte le plus. C'est la pièce qui manque à nos données.
- **Au-delà des tirs.** [Pipping-Gamón, Feng et Sabin](https://arxiv.org/abs/2512.00203) (2025, prépublication) proposent des xG qui comptent aussi les situations sans tir, grâce au suivi des joueurs.

## Le code

| Notebook | Contenu |
| --- | --- |
| [01_donnees](notebooks/01_donnees.ipynb) | Collecte et contrôles qualité |
| [02_exploration](notebooks/02_exploration.ipynb) | xG, buts, calibration, premières saisons |
| [03_protocole](notebooks/03_protocole.ipynb) | Choix de méthode et simulations |
| [04_resultats](notebooks/04_resultats.ipynb) | Les trois tests et le verdict |
| [05_robustesse](notebooks/05_robustesse.ipynb) | Variantes, puis contrôle avec StatsBomb |
| [06_figures](notebooks/06_figures.ipynb) | Les cinq figures, et trois en annexe |
| [07_critiques](notebooks/07_critiques.ipynb) | Réponses aux critiques : but « cash », cours du jeu, contres, saison 2024/25 |
| [08_controles](notebooks/08_controles.ipynb) | Les réponses du notebook 07 passées à l'épreuve des matchs simulés |
| [09_sans_tir](notebooks/09_sans_tir.ipynb) | Les attaques sans tir, invisibles pour les xG |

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

La dernière commande exécute les notebooks de 01 à 09, dans l'ordre. Pour les lire ou les lancer un par un, ouvrir `notebooks/` dans VS Code. Les données sont téléchargées au premier passage : environ 10 Mo pour Understat, et 6 Go lus en flux pour StatsBomb (notebook 05, plus environ 400 Mo pour le 07 et autant pour le 09). Les simulations des notebooks 03 et 08 sont déjà enregistrées ; les refaire prend environ une heure. Si un résultat change, relancer le notebook 06 après les 07, 08 et 09 (il lit leurs chiffres), puis `python -m src.rapport` pour les textes.

## Données et droits

- **Understat**, via [worldfootballR_data](https://github.com/JaseZiv/worldfootballR_data). Pas de licence claire : les données brutes ne sont pas republiées ici.
- **[StatsBomb Open Data](https://github.com/statsbomb/open-data)**, pour les notebooks 05, 07 et 09, et les figures 3, 4, 5 et « championnats ». Usage non commercial, selon leur [licence](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf). Les analyses et conclusions sont les nôtres, pas celles de StatsBomb.

  <a href="https://github.com/statsbomb/open-data"><img src="assets/logos/statsbomb_fond_clair.png" alt="Logo Hudl StatsBomb" width="220"></a>
- **Polices** : Instrument Serif, Inter et IBM Plex Mono, sous licence OFL (`assets/polices/`).

## La première version

Une v1 de ce projet concluait à un « mythe ». C'était trop fort, et elle avait des défauts de données et de méthode, résumés dans [RESULTATS.md](RESULTATS.md). Elle reste consultable avec le tag `v1`.

## À propos

**Kayou Ba**, Data Analyst / Data Scientist. Master MIAGE, Université de Bordeaux.
[Portfolio](https://kayouba.pro) · [GitHub](https://github.com/kayouba) · [LinkedIn](https://www.linkedin.com/in/kayouba/)
