# « Si tu ne marques pas, tu encaisses » : résultats

## 1. Le verdict

**Non concluant selon la règle fixée d'avance, mais une chose est exclue : que gâcher 1 xG de plus augmente le risque d'encaisser de 10 % ou plus.**

L'intervalle va de 0,906 à 1,018. Pour conclure « pas d'effet qui compte », il devait rester au-dessus de 0,909. C'est donc très serré, et le verdict est **fragile** : une fois corrigé le biais connu de notre méthode, il devient « non soutenu ». Il le devient aussi avec les xG non recalibrés : 0,96 (0,91 à 1,02).

## 2. Les trois tests

Cinq grands championnats, 2017/18 à 2023/24. Entre parenthèses : intervalle à 95 %.

| Test | Résultat | Matchs |
| --- | --- | --- |
| **H1, principal.** Risque d'encaisser pour +1 xG gâché, à contexte comparable | Risque relatif **0,96 (0,91 à 1,02)** | 12 605 |
| **H2, secondaire.** Risque d'encaisser dans les 10 minutes : grosse occasion ratée contre marquée | 12,5 % contre 11,0 %. À contexte égal, risque relatif **1,12 (1,05 à 1,20)** | 11 201 |
| **H3, descriptif.** À 0-0 à l'heure de jeu, l'équipe qui a créé nettement plus… | marque ensuite : **38 % (34 à 41)** ; encaisse : **22 % (19 à 25)** ; plus de but : 40 % (37 à 44) | 790 |

« xG gâché » : xG hors penalty créés sans marquer depuis le dernier but du match. Risque relatif de 1 : aucun effet.

## 3. La figure

![Gâcher des occasions n'augmente pas nettement le risque d'encaisser](outputs/figures/v2_1_resultat_substack.png)

## 4. Ce que l'analyse ne prouve pas

- **Que rater protège.** L'effet est à peine sous 1, et un effet nul reste compatible avec les données.
- **Que l'adage est faux en toute circonstance.** On mesure une moyenne, pas une équipe ni un match précis.
- **Ce qui se passe après un énorme gâchis.** Une équipe n'a plus de 1 xG gâché que dans 2,5 % des minutes. L'effet « pour +1 xG » vient surtout de quantités plus petites.
- **Qu'un raté n'a aucun effet immédiat.** H2 compare un raté à un but, pas à un moment ordinaire du match.
- **Que H2 soutient l'adage.** Après un but, le jeu s'arrête 58 secondes (médiane, StatsBomb). En tenant compte de ce temps perdu, l'écart tombe à environ 1,02 (0,95 à 1,09). Ce calcul est approximatif et a été décidé après avoir vu H2.
- **Quoi que ce soit sur les tournois.** 314 matchs, risque relatif 1,09 (0,68 à 1,76) : on ne peut pas savoir.
- **Que les expulsions ne jouent aucun rôle.** Elles sont absentes d'Understat. Sur 1 517 matchs de 2015/16, les contrôler fait passer l'effet de 0,91 à 0,93.

Le résultat ne vient pas du modèle de xG : sur ces mêmes matchs, Understat donne 0,90 et StatsBomb 0,91. Aucun championnat ne se détache : de 0,93 (Premier League) à 1,01 (Bundesliga).

## 5. Ce qui a changé depuis la v1

- **Les données** : cinq championnats complets, au lieu d'un mélange où beaucoup de saisons ne contenaient que les matchs d'un seul club.
- **Les buts** : ceux contre son camp sont comptés.
- **La comparaison** : à score, minute, force des équipes et domination du jour comparables.
- **L'incertitude** : calculée par match, et non comme si chaque minute était indépendante.
- **La règle du jeu** : verdict fixé avant de voir les résultats, sur des saisons mises de côté.

**Le verdict de la v1 tient-il ?** En partie. Elle disait « mythe ». On ne trouve toujours pas de danger supplémentaire, mais « mythe » et « que du hasard » allaient trop loin : nos données laissent la place à de petits effets.

## 6. Les écarts au protocole

- Aucun sur H1, H2, H3 ni sur la règle de verdict.
- Ajouté après avoir vu H2 : la mesure du temps mort après un but.
- Ajouté pour la figure 5 : H1 par championnat, sans verdict.
- Tournois analysés sans contrôle de la force des équipes.

Tout est daté dans [PROTOCOLE.md](PROTOCOLE.md).

## 7. Trois formulations exactes

1. « Sur 12 605 matchs, on ne voit pas qu'une équipe qui gâche ses occasions encaisse nettement plus. »
2. « À 0-0 à l'heure de jeu, l'équipe qui a nettement plus créé marque le but suivant dans 38 % des cas, et l'encaisse dans 22 %. »
3. « L'effet est peut-être nul, ou léger dans un sens ou dans l'autre. Mais une hausse du risque de 10 % ou plus par xG gâché, on peut l'écarter. »

---

*Données : Understat, via worldfootballR_data ; StatsBomb Open Data. Fichier généré par `python -m src.rapport`.*
