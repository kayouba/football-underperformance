# Protocole : « si tu ne marques pas, tu encaisses »

Statut : **définitif**, validé par Kayou le 22 décembre 2026, avant toute estimation sur les saisons de confirmation.

## 1. Ce qu'on savait déjà

Ce protocole n'est pas écrit à l'aveugle.

- **La v1** concluait à un « mythe », avec des effets souvent négatifs. 230 des 12 607 matchs de la confirmation y figuraient déjà (Barça, PSG, Leverkusen), soit 1,8 %.
- **L'exploration** (2014/15 à 2016/17) a été analysée dans les notebooks 02 et 03. L'effet y va plutôt à l'inverse de l'adage. Ces saisons ne servent pas au verdict.
- **Sur la confirmation** (2017/18 à 2023/24), seuls des contrôles qualité ont été faits : score, nombre de matchs, calibration des xG. Aucun lien entre occasions gâchées et buts encaissés n'y a été calculé dans la v2.
- **Le contrôle de la domination du jour** a été ajouté après des simulations, et non d'après son effet sur de vraies données (notebook 03).

## 2. Données

- Source : Understat, via worldfootballR_data (archive figée, empreintes vérifiées). Cinq grands championnats.
- Exclus : 5 matchs au score faux (2014/15) et 2 matchs sans xG (Chievo-Udinese 2017/18, Girona-Alavés 2023/24). Confirmation : **12 605 matchs**.
- Temps observé : minutes Understat **0 à 89**, soit les 90 minutes réglementaires. Les tirs du temps additionnel de la 1re période, quand on les reconnaît, sont rangés à la minute 44.
- xG recalibrés : multipliés, pour chaque saison, par le ratio buts / xG hors penalty de cette saison.

## 3. H1, test principal : l'accumulation

**Question.** À contexte comparable, une équipe qui a accumulé plus de xG sans marquer encaisse-t-elle plus vite ?

| Élément | Définition |
| --- | --- |
| Unité | Équipe × minute |
| Résultat | L'équipe encaisse au moins un but à cette minute, buts contre son camp compris |
| Exposition | xG hors penalty de l'équipe depuis le dernier but du match, connus **avant** la minute |
| Modèle | Régression de Poisson, un effet libre pour chaque minute, erreurs groupées par match |
| Effet rapporté | Risque relatif pour +1 xG gâché, intervalle à 95 % |

**Contrôles**
1. Temps depuis le dernier but, en 6 tranches (bornes 5, 10, 20, 30 et 45 minutes).
2. Écart au score, en 5 classes (de −2 ou moins à +2 ou plus), et domicile.
3. Force des deux équipes : logarithme des xG pour et contre par match, sur les **autres** matchs de la saison.
4. Championnat et saison.
5. xG adverses depuis le dernier but.
6. Domination du jour : xG et tirs créés depuis le coup d'envoi par chaque équipe, sans remise à zéro, comparés à son habitude.

**Règle de verdict**, appliquée une seule fois à la confirmation :

| Intervalle à 95 % du risque relatif | Verdict |
| --- | --- |
| Entièrement au-dessus de 1,10 | **Confirmé** |
| Entièrement en dessous de 1/1,10 | **L'inverse est vrai** |
| Entièrement entre 1/1,10 et 1,10 | **Non soutenu** : pas d'effet qui compte |
| Tout autre cas | **Non concluant**, en précisant ce qu'on peut exclure |

**Limite d'interprétation.** H1 compare des équipes qui ont plus ou moins créé sans marquer. Un verdict « l'inverse est vrai » voudrait dire que ces équipes encaissent moins, **pas** que rater protège.

**Biais connu.** Dans les mondes simulés (notebook 03), la méthode donne en moyenne 0,99 quand la vérité vaut 1, et 0,96 si la domination change à la mi-temps. Elle sous-estime aussi un peu les effets injectés (1,08 pour 1,10). Donc, en plus du verdict officiel, on refait le calcul en divisant l'effet et son intervalle par 0,96. Si le verdict change, il est publié avec la mention **« fragile »**.

**Ce que la règle peut donner.** Sur 300 mondes sans effet, elle n'a jamais dit « confirmé » ni « l'inverse est vrai ». Mais elle a dit « non concluant » dans 37 % des cas, ou 55 % avec une domination changeante. Un effet de 1,10 est distingué de 1 dans 73 % des cas, et un effet de 1,25 est « confirmé » dans 90 % des cas.

La forme de l'effet est aussi publiée par tranches de xG gâché : 0 ; 0 à 0,25 ; 0,25 à 0,5 ; 0,5 à 1 ; 1 à 1,5 ; plus de 1,5. Elle ne change pas le verdict.

## 4. H2, test secondaire : ratée ou marquée

- **Cas étudiés** : tirs hors penalty à xG brut ≥ 0,3, minutes 0 à 79. Si une équipe en a plusieurs dans la même minute, on garde le dernier.
- **Résultat** : l'équipe encaisse entre ce tir et la fin de la 10e minute suivante.
- **Comparaison** : ratée contre marquée, régression de Poisson, erreurs groupées par match.
- **Contrôles** : xG du tir, minute (tranches de 15), écart au score avant le tir, domicile, force des deux équipes, domination du jour, championnat et saison.
- **Effet rapporté** : risque relatif, ratée par rapport à marquée, et les deux pourcentages bruts.
- **Interprétation** : marquer change le score et donne l'engagement à l'adversaire. Le test compare deux suites de match, il n'isole pas un effet mental. Pas de verdict.

## 5. H3, chiffre descriptif

- **Cas étudiés** : matchs à 0-0 après 60 minutes, où une équipe a au moins 0,5 xG recalibré de plus que l'autre, hors penalty.
- **Résultat** : qui marque le but suivant avant la 90e minute (l'équipe qui a créé plus, l'autre, ou personne).
- **Présentation** : trois pourcentages avec leurs intervalles à 95 %, sans contrôle de la force, et présentés comme tels.

## 6. Analyses de sensibilité

Six, pas une de plus, toutes publiées :

1. H1 seulement à égalité.
2. H1 sans les minutes 44 à 52 (mi-temps mélangées).
3. H1 avec les xG bruts, non recalibrés.
4. H1 sans le contrôle de domination du jour.
5. H1 avec les penalties dans l'exposition.
6. H2 avec un seuil de grosse occasion à 0,2.

Elles ne changent pas le verdict. Si l'une d'elles donnerait un autre verdict, c'est écrit à côté du résultat principal.

Les expulsions sont absentes de la source. Elles seront contrôlées à la minute sur StatsBomb, séparément. StatsBomb ne change pas le verdict.

## 7. Règles d'exécution

- Le code de H1, H2 et H3 est écrit et testé sur l'exploration, commité, puis lancé **une fois** sur la confirmation.
- La p-value est bilatérale et secondaire. Aucun chiffre publié n'est tapé à la main.
- Tout changement après le commit de ce fichier est daté et justifié ci-dessous.

## 8. Écarts au brief, décidés avant la confirmation

| Brief | Protocole | Raison |
| --- | --- | --- |
| Minutes 1 à 90 | Minutes 0 à 89 | Understat compte à partir de 0 |
| Force par les cotes d'avant-match | xG des autres matchs de la saison | Conditions d'usage de football-data.co.uk |
| Rejouer les vrais tirs dans les simulations | Simuler aussi les tirs | Les vrais tirs contiennent déjà l'effet cherché |
| Pas de contrôle du temps depuis le dernier but | Ajouté | Lié mécaniquement au xG gâché |
| Pas de contrôle de la domination du jour | Ajouté | Sans lui, le modèle trouve un effet dans des mondes qui n'en ont pas |
| Variante sans les matchs avec expulsion | Reportée sur StatsBomb | Donnée absente d'Understat |

## 9. Journal des changements

Les hypothèses, le modèle principal et la règle de verdict n'ont pas changé.

- **22 décembre 2026, après le résultat principal. Ajout hors protocole** : mesure du temps mort entre un but et l'engagement (StatsBomb), pour interpréter H2. Décidé après avoir vu H2, donc présenté comme tel (notebook 05).
- **22 décembre 2026. Tournois sans contrôle de la force** : les équipes y jouent trop peu de matchs. Un classement Elo a été écarté, car l'incertitude vient d'abord du nombre de matchs.
- **22 décembre 2026, avant le calcul. H1 par championnat** : prévu dans le brief pour la figure 5, mais oublié dans ce protocole. Vue descriptive, sans verdict par championnat.
- **22 décembre 2026, après publication interne des résultats. Analyses exploratoires X1 à X10**, décrites en section 10. Demandées par Kayou après une relecture critique.
- **22 décembre 2026, après X6. Diagnostic ajouté** : effet selon la minute où commencent les fenêtres, et selon le délai après la mesure. Il sert à comprendre pourquoi X6 donne plus que H1. Un test de stabilité entre saisons est aussi ajouté à X8.
- **22 décembre 2026. Figures refaites pour le grand public** : résultats traduits en « sur 100 », et trois matchs exemples choisis par une règle (plus gros écart de xG à 0-0 après 60 minutes, pour chaque issue).
- **22 décembre 2026. Contrôles X11 à X14**, décrits en section 11. Une nouvelle relecture montre que X1, X3 et X6 n'ont jamais été essayés sur des matchs simulés, contrairement à H1.
- **22 décembre 2026, après X12. Contrôle X15 ajouté**, avant son calcul. X13 corrige un chiffre déjà publié : 10,6 % était extrapolé, la valeur comptée est 11,5 %.
- **22 décembre 2026. X16 ajouté**, avant son calcul (section 12) : les attaques sans tir. Présentation du verdict : la catégorie reste « non concluant », mais les textes grand public la traduisent en langage courant.
- **22 décembre 2026, pendant le calcul de X16. Repère ajouté à X16c** : la part de buts encaissés en 30 secondes prises au hasard, et le rapport entre les deux groupes avec son intervalle. Ajouté après avoir vu les deux premières parts, pour éviter de lire « deux fois plus » sans savoir que c'est rare.
- **22 décembre 2026. Match d'ouverture des textes** : Allemagne-Corée du Sud 2018, choisi parce qu'il est connu et qu'il donne raison à l'adage. Il illustre, il ne compte dans aucun test. Les figures sont renumérotées et les critiques ont leur propre document, `CRITIQUES.md`.

## 10. Analyses exploratoires

Écrites **avant** leur calcul, mais **après** avoir vu H1, H2 et H3. Elles répondent à des critiques, elles ne changent pas le verdict. Toutes sont publiées. Avec autant d'intervalles à 95 %, on s'attend à ce qu'un ou deux s'écartent de 1 par hasard.

Sauf mention contraire : saisons de confirmation, modèle et contrôles de H1.

| | Question | Méthode |
| --- | --- | --- |
| **X1** | Une grosse occasion ratée se paie-t-elle cash ? | Occasion ratée (xG brut ≥ 0,3, hors penalty) dans les 1 à 5, 6 à 10 ou 11 à 15 minutes précédentes, contre un moment sans. Remise à zéro à chaque but. Publié avec et sans le contrôle de domination |
| **X2** | Le 38/22 de H3 est-il attendu d'équipes de cette force ? | Modèle à trois issues appris sur les 0-0 à l'heure de jeu de **l'exploration**, avec la force des équipes seulement, puis appliqué aux matchs de H3. Intervalle par bootstrap des matchs |
| **X3** | Marque-t-on « contre le cours du jeu » ? | Cours du jeu : écart de xG hors penalty sur les 15 minutes précédentes, d'au moins 0,5. Part des buts marqués par l'équipe dominée, et risque d'encaisser de l'équipe qui domine (contrôles : temps depuis le but, score, force) |
| **X4** | Domine-t-on plus au risque d'un contre ? | StatsBomb 2015/16 : tirs et buts adverses venus d'un contre, selon le cours du jeu, mêmes contrôles que X3 |
| **X5** | Et dans le temps additionnel ? | Une ligne par équipe et par match : xG gâché à la 90e, puis but encaissé après |
| **X6** | La méthode « minute par minute » change-t-elle la réponse ? | Neuf fenêtres de 10 minutes sans recouvrement. Tout est mesuré au début de la fenêtre |
| **X7** | À 0-0, xG gâché et xG créé sont le même chiffre. Où l'effet est-il mesuré ? | H1 à 0-0, puis H1 après le premier but, avec et sans le contrôle de domination |
| **X8** | L'effet est-il stable dans le temps ? | H1 pour chacune des dix saisons, exploration comprise |
| **X9** | Les choix techniques comptent-ils ? | Erreurs groupées par club et saison. Puis force calculée sur les matchs **déjà joués** seulement, à partir du 6e match de chaque équipe |
| **X10** | Et sur des matchs jamais vus ? | H1 inchangé sur 2024/25, d'août 2024 au 4 janvier 2025 (fin de l'archive). Trop peu de matchs pour confirmer seul : on regarde si l'intervalle contient le résultat principal |

## 11. Contrôles des analyses exploratoires

Écrits **avant** leur calcul, mais **après** avoir vu tout le reste. Ils ne changent pas le verdict. Tous sont publiés, même si un chiffre déjà en ligne doit être corrigé.

| | Question | Méthode |
| --- | --- | --- |
| **X11** | Si l'effet valait vraiment 1,10, verrait-on 0,96 ? | Simulations déjà faites (notebook 03) : part des mondes où l'estimation est aussi basse que la nôtre, pour un vrai effet de 1, 1,10 et 1,25. Puis effet corrigé : l'effet réel qui donnerait en moyenne notre estimation, avec un intervalle fondé sur la dispersion des simulations |
| **X12** | X1, X3 et X6 voient-ils un effet là où il n'y en a pas ? | Les mêmes calculs sur 60 mondes sans effet de la taille de la confirmation (30 avec une domination constante, 30 où elle change à la mi-temps). Pour chaque chiffre publié : moyenne des mondes, et place du vrai résultat parmi eux |
| **X13** | « En 10 minutes, l'équipe dominée marque dans 10,6 % des cas » : est-ce mesuré ? | Non, c'était extrapolé depuis le taux par minute. On compte directement les équipes qui encaissent dans les 10 minutes suivantes, de la 15e à la 80e. Le chiffre mesuré remplace l'ancien |
| **X14** | Et avec toutes les saisons ? | H1 sur les dix saisons, exploration comprise. Descriptif : l'exploration a servi à choisir la méthode |
| **X15** | Y a-t-il un petit effet retardé ? Ajouté **après X12**, qui place le 1,04 de X6 au-dessus de presque tous les mondes sans effet | Fenêtres glissantes : à chaque minute de 0 à 80, encaisse-t-on dans les 10 minutes qui commencent ? Modèle et contrôles de H1, erreurs groupées par match. Aucun découpage n'est privilégié, alors que le 1,04 de X6 est le plus haut des dix possibles. Refait dans les 60 mondes de X12, puis corrigé : effet et intervalle divisés par la moyenne de ces mondes |

## 12. X16 : les attaques que les xG ne voient pas

Demandé par Kayou : les xG ignorent toute action sans tir (dernière passe ratée, hors-jeu, ballon perdu dans la surface). Écrit **avant** le calcul, **après** tout le reste. Exploratoire, ne change pas le verdict.

- **Données** : StatsBomb Open Data, les 1 517 matchs de championnat de 2015/16 (même version figée). Cette saison fait partie de l'exploration.
- **Attaque dangereuse** : une possession où l'équipe entre dans la surface balle au pied, y tente une passe (réussie, ratée ou hors-jeu), ou tire. Les possessions qui commencent par un penalty sont écartées.
- **Attaque avortée** : une attaque dangereuse qui se termine **sans aucun tir**.
- **a.** Quelle part des attaques dangereuses ne finit par aucun tir, donc reste invisible pour les xG ?
- **b.** H1 en remplaçant le xG gâché par le nombre d'attaques avortées depuis le dernier but. Mêmes contrôles que H1, plus les attaques avortées adverses et celles des deux équipes depuis le coup d'envoi, comparées à leur habitude. Effet rapporté : risque relatif pour **+10 attaques avortées**, avec le xG gâché dans le même modèle.
- **c.** La perte de balle se paie-t-elle tout de suite ? Part des attaques avortées suivies d'un but encaissé dans les 30 secondes, comparée aux attaques finies par un tir sans but. Descriptif.
- **Limites connues d'avance** : une seule saison, donc des intervalles larges ; le placement des joueurs sans ballon reste invisible.

