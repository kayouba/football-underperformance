# « Si tu ne marques pas, tu encaisses » : résultats

## 1. Le verdict

**Non concluant selon la règle fixée d'avance, mais notre méthode exclut que gâcher 1 xG de plus augmente le risque d'encaisser de 10 % ou plus.**

L'intervalle va de 0,906 à 1,018. Pour conclure « pas d'effet qui compte », il devait rester au-dessus de 0,909. C'est donc très serré, et le verdict est **fragile** : une fois corrigé le biais connu de notre méthode, il devient « non soutenu ». Il le devient aussi avec les xG non recalibrés : 0,96 (0,91 à 1,02).

Un contrôle va dans le même sens : sur 100 mondes simulés où l'effet vaut vraiment 1,10, **aucun** ne donne un chiffre aussi bas que le nôtre.

## 2. Les trois tests

Cinq grands championnats, 2017/18 à 2023/24. Entre parenthèses : intervalle à 95 %.

| Test | Résultat | Matchs |
| --- | --- | --- |
| **H1, principal.** Risque d'encaisser pour +1 xG gâché, à contexte comparable | Risque relatif **0,96 (0,91 à 1,02)** | 12 605 |
| **H2, secondaire.** Risque d'encaisser dans les 10 minutes : grosse occasion ratée contre marquée | 12,5 % contre 11,0 %. À contexte égal, risque relatif **1,12 (1,05 à 1,20)** | 11 201 |
| **H3, descriptif.** À 0-0 à l'heure de jeu, l'équipe qui a créé nettement plus… | marque ensuite : **38 % (34 à 41)** ; encaisse : **22 % (19 à 25)** ; plus de but : 40 % (37 à 44) | 790 |

« xG gâché » : xG hors penalty créés sans marquer depuis le dernier but du match. Risque relatif de 1 : aucun effet.

## 3. La figure

![Occasions gâchées ou pas, le risque d'encaisser est presque le même](outputs/figures/v2_1_meme_risque_substack.png)

Cette figure traduit le résultat en « sur 100 équipes », avec la mesure par fenêtres de 10 minutes (partie 5). Le résultat du test principal est cité dessous.

## 4. Ce que l'analyse ne prouve pas

- **Que rater protège.** L'effet est à peine sous 1, et un effet nul reste compatible avec les données.
- **Que l'adage est faux en toute circonstance.** On mesure une moyenne, pas une équipe ni un match précis.
- **Que le contre assassin n'existe pas.** Quand on domine, le risque de subir un but en contre est de 1,25 (0,72 à 2,16) : trop imprécis pour conclure.
- **Ce qui se passe après un énorme gâchis.** Une équipe n'a plus de 1 xG gâché que dans 2,5 % des minutes. L'effet « pour +1 xG » vient surtout de quantités plus petites.
- **Que H2 soutient l'adage.** Après un but, le jeu s'arrête 58 secondes (médiane, StatsBomb). En tenant compte de ce temps perdu, l'écart tombe à environ 1,02 (0,95 à 1,09). Ce calcul est approximatif et a été décidé après avoir vu H2.
- **Quoi que ce soit sur les tournois.** 314 matchs, risque relatif 1,09 (0,68 à 1,76) : on ne peut pas savoir.
- **Que les expulsions ne jouent aucun rôle.** Elles sont absentes d'Understat. Sur 1 517 matchs de 2015/16, les contrôler fait passer l'effet de 0,91 à 0,93.

Le résultat ne vient pas du modèle de xG : sur ces mêmes matchs, Understat donne 0,90 et StatsBomb 0,91. Aucun championnat ne se détache : de 0,93 (Premier League) à 1,01 (Bundesliga).

## 5. Les critiques les plus dures, et nos réponses

Analyses **exploratoires**, faites après avoir vu les résultats ([notebook 07](notebooks/07_critiques.ipynb), puis contrôles dans le [notebook 08](notebooks/08_controles.ipynb)). Elles ne changent pas le verdict.

| Critique | Réponse |
| --- | --- |
| « Une grosse occasion ratée se paie cash. » | Non : dans les 5 minutes après, le risque est de **0,91 (0,86 à 0,97)** par rapport à un moment sans gros raté. Entre 11 et 15 minutes après : 1,06 (0,99 à 1,14). |
| « 38 contre 22, c'est banal. » | Oui. Des équipes de même force auraient fait 37 % et 22 %. Dominer une heure sans marquer ne change donc rien de visible. |
| « Et le but contre le cours du jeu ? » | Il existe : quand une équipe domine nettement, **37 %** des buts sont marqués par l'autre. Mais celle-ci marque moins souvent que d'habitude : dans 11,5 % des cas sur les 10 minutes suivantes, contre 14,2 % dans un match équilibré. |
| « Et le temps additionnel ? » | Risque de 1,02 (0,86 à 1,22) : pas de signe de l'adage, mais peu précis. |
| « Minute par minute, c'est artificiel. » | **Critique en partie fondée.** Par fenêtres de 10 minutes, on trouve 1,04 (0,98 à 1,103). Une hausse de 10 % n'y est pas tout à fait exclue. C'est le découpage le plus favorable à l'adage : sans découpage privilégié, on trouve 1,02 (0,96 à 1,08), et 10 à 17 % des mondes simulés sans effet montent aussi haut. Un petit effet retardé reste possible, pas établi. |
| « À 0-0, gâcher et dominer sont le même chiffre. » | **Critique fondée.** À 0-0, le résultat est très imprécis : 0,80 (0,60 à 1,05). L'essentiel de l'information vient d'après le premier but. |
| « L'effet change avec les saisons. » | Il était plus bas avant 2020. L'écart entre saisons reste compatible avec le hasard (p = 0,17), et on ne sait pas l'expliquer. |
| « Votre test ne pouvait pas conclure. » | **Critique fondée.** Dans des matchs simulés sans aucun effet, il répond « non concluant » dans 37 à 55 % des cas. |
| « Vos analyses annexes n'ont jamais été testées. » | **Critique fondée**, et réparée ([notebook 08](notebooks/08_controles.ipynb)). Un chiffre était faux : l'équipe dominée marque dans 11,5 % des cas en 10 minutes, pas 10,6 %. |
| « Prenez toutes les saisons. » | Sur 18 076 matchs : 0,93 (0,88 à 0,97). Encore moins favorable à l'adage, mais les trois saisons ajoutées ont servi à choisir la méthode. |
| « Refaites-le sur d'autres matchs. » | Sur 833 matchs de 2024/25 jamais regardés : 0,95 (0,76 à 1,19). Compatible, mais trop peu pour confirmer. |

Deux points restent sans réponse : les expulsions, absentes d'Understat, et l'absence de relecture extérieure. Le protocole n'a pas non plus été déposé chez un tiers : ses dates sont celles de nos propres commits.

## 6. Ce qui a changé depuis la v1

- **Les données** : cinq championnats complets, au lieu d'un mélange où beaucoup de saisons ne contenaient que les matchs d'un seul club.
- **Les buts** : ceux contre son camp sont comptés.
- **La comparaison** : à score, minute, force des équipes et domination du jour comparables.
- **L'incertitude** : calculée par match, et non comme si chaque minute était indépendante.
- **La règle du jeu** : verdict fixé avant de voir les résultats, sur des saisons mises de côté.

**Le verdict de la v1 tient-il ?** En partie. Elle disait « mythe ». On ne trouve toujours pas de danger supplémentaire, mais « mythe » et « que du hasard » allaient trop loin : nos données laissent la place à de petits effets.

## 7. Les écarts au protocole

- Aucun sur H1, H2, H3 ni sur la règle de verdict.
- Ajouté après avoir vu H2 : la mesure du temps mort après un but.
- Ajouté pour la figure 5 : H1 par championnat, sans verdict.
- Ajoutées après une relecture critique : les dix analyses de la partie 5, puis cinq contrôles. L'un d'eux a corrigé un chiffre déjà publié.
- Tournois analysés sans contrôle de la force des équipes.

Tout est daté dans [PROTOCOLE.md](PROTOCOLE.md).

## 8. Quatre formulations exactes

1. « Sur 12 605 matchs, on ne voit pas qu'une équipe qui gâche ses occasions encaisse nettement plus. »
2. « À 0-0 à l'heure de jeu, l'équipe qui a nettement plus créé marque le but suivant dans 38 % des cas, et l'encaisse dans 22 %. »
3. « L'effet est peut-être nul, ou léger dans un sens ou dans l'autre. Une hausse de 10 % ou plus par xG gâché est peu vraisemblable. »
4. « Le but contre le cours du jeu existe : quand une équipe domine nettement, plus d'un but sur trois est marqué par l'autre. Mais dominer ne rend pas plus vulnérable. »

---

*Données : Understat, via worldfootballR_data ; StatsBomb Open Data. Les analyses et conclusions sont les nôtres, pas celles de StatsBomb. Fichier généré par `python -m src.rapport`.*

<a href="https://github.com/statsbomb/open-data"><img src="assets/logos/statsbomb_fond_clair.png" alt="Logo Hudl StatsBomb" width="220"></a>
