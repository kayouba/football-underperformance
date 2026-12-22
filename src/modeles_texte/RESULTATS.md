# « Si tu ne marques pas, tu encaisses » : résultats

## 1. Le verdict

**{{Verdict}} selon la règle fixée d'avance, mais une chose est exclue : que gâcher 1 xG de plus augmente le risque d'encaisser de {{limite}} ou plus.**

L'intervalle va de {{h1_bas3}} à {{h1_haut3}}. Pour conclure « pas d'effet qui compte », il devait rester au-dessus de {{limite_bas3}}. C'est donc très serré, et le verdict est **fragile** : une fois corrigé le biais connu de notre méthode, il devient « {{verdict_corrige}} ». Il le devient aussi avec les xG non recalibrés : {{xg_bruts}}.

## 2. Les trois tests

Cinq grands championnats, {{periode}}. Entre parenthèses : intervalle à 95 %.

| Test | Résultat | Matchs |
| --- | --- | --- |
| **H1, principal.** Risque d'encaisser pour +1 xG gâché, à contexte comparable | Risque relatif **{{h1}}** | {{matchs}} |
| **H2, secondaire.** Risque d'encaisser dans les 10 minutes : grosse occasion ratée contre marquée | {{h2_ratee}} contre {{h2_marquee}}. À contexte égal, risque relatif **{{h2}}** | {{h2_matchs}} |
| **H3, descriptif.** À 0-0 à l'heure de jeu, l'équipe qui a créé nettement plus… | marque ensuite : **{{h3_marque}}** ; encaisse : **{{h3_encaisse}}** ; plus de but : {{h3_personne}} | {{h3_matchs}} |

« xG gâché » : xG hors penalty créés sans marquer depuis le dernier but du match. Risque relatif de 1 : aucun effet.

## 3. La figure

![Gâcher des occasions n'augmente pas nettement le risque d'encaisser](outputs/figures/v2_1_resultat_substack.png)

## 4. Ce que l'analyse ne prouve pas

- **Que rater protège.** L'effet est à peine sous 1, et un effet nul reste compatible avec les données.
- **Que l'adage est faux en toute circonstance.** On mesure une moyenne, pas une équipe ni un match précis.
- **Ce qui se passe après un énorme gâchis.** Une équipe n'a plus de 1 xG gâché que dans {{rare}} des minutes. L'effet « pour +1 xG » vient surtout de quantités plus petites.
- **Qu'un raté n'a aucun effet immédiat.** H2 compare un raté à un but, pas à un moment ordinaire du match.
- **Que H2 soutient l'adage.** Après un but, le jeu s'arrête {{arret}} secondes (médiane, StatsBomb). En tenant compte de ce temps perdu, l'écart tombe à environ {{h2_corrige}}. Ce calcul est approximatif et a été décidé après avoir vu H2.
- **Quoi que ce soit sur les tournois.** {{tournois_matchs}} matchs, risque relatif {{tournois}} : on ne peut pas savoir.
- **Que les expulsions ne jouent aucun rôle.** Elles sont absentes d'Understat. Sur {{communs}} matchs de 2015/16, les contrôler fait passer l'effet de {{sb15}} à {{rouges}}.

Le résultat ne vient pas du modèle de xG : sur ces mêmes matchs, Understat donne {{us15}} et StatsBomb {{sb15}}. Aucun championnat ne se détache : de {{ch_bas}} à {{ch_haut}}.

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

1. « Sur {{matchs}} matchs, on ne voit pas qu'une équipe qui gâche ses occasions encaisse nettement plus. »
2. « À 0-0 à l'heure de jeu, l'équipe qui a nettement plus créé marque le but suivant dans {{h3_marque_part}} des cas, et l'encaisse dans {{h3_encaisse_part}}. »
3. « L'effet est peut-être nul, ou léger dans un sens ou dans l'autre. Mais une hausse du risque de {{limite}} ou plus par xG gâché, on peut l'écarter. »

---

*Données : Understat, via worldfootballR_data ; StatsBomb Open Data. Fichier généré par `python -m src.rapport`.*
