# « Si tu ne marques pas, tu encaisses » : résultats

## 1. Le verdict

**Pas de punition visible.** Sur 12 605 matchs, une équipe qui gâche ses occasions n'encaisse pas nettement plus que les autres : environ 14 équipes sur 100 dans les 10 minutes, contre 14 sur 100 quand rien n'a été gâché. Au plus haut de la marge d'erreur, cela ferait une à deux équipes de plus sur 100. Ces chiffres « sur 100 » viennent d'une mesure annexe, par tranches de 10 minutes ; le test principal est dans le tableau.

![Occasions gâchées ou pas, le risque d'encaisser est presque le même](outputs/figures/v2_1_meme_risque_substack.png)

## 2. Les trois tests

Cinq grands championnats, 2017/18 à 2023/24. Entre parenthèses : intervalle à 95 %. Un risque de 1 veut dire « aucun effet ».

| Question | Résultat | Matchs |
| --- | --- | --- |
| **H1, le test principal.** Gâcher l'équivalent d'un but (1 xG) augmente-t-il le risque d'encaisser ? | Risque multiplié par **0,96 (0,91 à 1,02)** | 12 605 |
| **H2.** Dans les 10 minutes après une grosse occasion, qui encaisse le plus : celui qui l'a ratée ou celui qui l'a marquée ? | 12,5 % contre 11,0 %, soit **1,12 (1,05 à 1,20)** à contexte égal. Une bonne part de l'écart semble venir du temps perdu à célébrer un but : en le corrigeant (calcul approximatif), on trouve 1,02 (0,95 à 1,09) | 11 201 |
| **H3.** À 0-0 à l'heure de jeu, l'équipe qui a créé nettement plus… | marque ensuite : **38 % (34 à 41)** ; encaisse : **22 % (19 à 25)** ; plus de but avant la 90e : 40 % (37 à 44) | 790 |

**La catégorie officielle est « non concluant ».** Notre règle, écrite avant de voir les résultats, demandait d'écarter un effet de 10 % dans les **deux** sens. Une hausse de 10 % est écartée. Une baisse de 10 % ne l'est pas tout à fait : l'intervalle descend à 0,906, il fallait 0,909. Dans ce test, le doute qui reste porte donc sur « gâcher protège un peu », pas sur l'adage.

## 3. Ce que l'analyse ne prouve pas

- **Que rater protège**, ni que l'adage est faux pour toutes les équipes. On mesure une moyenne.
- **Qu'une hausse un peu retardée est impossible.** Compté par tranches de 10 minutes, le risque est de 1,04 (0,98 à 1,103) : 10 % y est tout juste à la limite.
- **Que les occasions sans tir ne comptent pas.** Les xG ne voient que les tirs. Or 64,5 % des attaques dangereuses finissent sans tirer : passe ratée, ballon perdu, hors-jeu. En les comptant, l'adage ne revient pas : 0,94 (0,80 à 1,11) pour 10 attaques sans tir de plus. Mais cela ne porte que sur une saison.
- **Que le contre assassin n'existe pas.** Quand on domine, ce risque est de 1,25 (0,72 à 2,16) : trop imprécis. Même problème pour les tournois, à 1,09 (0,68 à 1,76).
- **Que les expulsions ne jouent pas.** Elles manquent dans Understat. Contrôlées sur StatsBomb, elles changent peu l'effet : de 0,91 à 0,93.

Les objections une par une, avec les chiffres : **[CRITIQUES.md](CRITIQUES.md)**.

## 4. Depuis la première version

Championnats complets au lieu de saisons centrées sur un club, buts contre son camp comptés, comparaison à score, minute, force et domination comparables, incertitude calculée par match, règle fixée d'avance. La v1 parlait de « mythe » : c'était trop fort. On ne voit pas de danger en plus, mais un petit effet reste possible.

## 5. Les écarts au protocole

Aucun sur H1, H2, H3 ni sur la règle de verdict. Ajoutés ensuite, et datés dans [PROTOCOLE.md](PROTOCOLE.md) : le temps mort après un but, H1 par championnat et seize analyses exploratoires. L'une a corrigé un chiffre déjà publié, la dernière mesure les attaques sans tir. Les tournois sont analysés sans contrôle de la force des équipes.

## 6. Trois phrases exactes

1. « Sur 12 605 matchs, on ne voit pas qu'une équipe qui gâche ses occasions soit punie. »
2. « À 0-0 à l'heure de jeu, l'équipe qui a nettement plus créé marque le but suivant 38 fois sur 100, et l'encaisse 22 fois. »
3. « Le but contre le cours du jeu existe : quand une équipe domine nettement, 37 buts sur 100 sont pour l'autre. Mais dominer n'expose pas plus. »

---

*Données : Understat, via worldfootballR_data ; StatsBomb Open Data. Les analyses et conclusions sont les nôtres, pas celles de StatsBomb. Fichier généré par `python -m src.rapport`.*

<a href="https://github.com/statsbomb/open-data"><img src="assets/logos/statsbomb_fond_clair.png" alt="Logo Hudl StatsBomb" width="220"></a>
