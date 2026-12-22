# Les critiques les plus dures, et nos réponses

Ce document complète [RESULTATS.md](RESULTATS.md). Ce sont des analyses **exploratoires**, faites après avoir vu les résultats. Elles ne changent pas le verdict. Entre parenthèses : intervalle à 95 %. Un risque de 1 veut dire « aucun effet ».

Détails : [notebook 07](notebooks/07_critiques.ipynb), contrôles dans le [notebook 08](notebooks/08_controles.ipynb), attaques sans tir dans le [notebook 09](notebooks/09_sans_tir.ipynb).

## Les objections du terrain

| On nous dit | On répond |
| --- | --- |
| « Un gros raté, et on prend le but dans la foulée. » | Non : dans les 5 minutes après, le risque est de **{{cash}}** par rapport à un moment sans gros raté. Entre 11 et 15 minutes après : {{cash_tard}}. |
| « Les xG ne comptent que les tirs. La dernière passe ratée, le hors-jeu, vous ne les voyez pas. » | **C'est vrai.** {{sans_tir}} des attaques dangereuses finissent sans tir (StatsBomb, {{communs}} matchs de 2015/16). En les ajoutant, on ne voit toujours pas l'adage : {{avortees}} pour 10 attaques sans tir de plus. L'intervalle est large : une seule saison. |
| « Il faut finir ses actions. » | **Plutôt oui.** Une attaque sans tir est suivie d'un but encaissé dans les 30 secondes {{foulee_sans}} fois sur 1 000, contre {{foulee_tir}} après un tir sans but : {{foulee_rr}} fois plus. Mais cela reste moins que 30 secondes prises au hasard ({{foulee_hasard}}). Chiffre brut, sans contrôle du score ni de la force. |
| « Et le but contre le cours du jeu ? » | Il existe : quand une équipe domine nettement, **{{contre_cours}}** des buts sont pour l'autre. Mais celle-ci marque moins souvent que d'habitude : dans {{cours_domine}} des cas sur les 10 minutes suivantes, contre {{cours_equilibre}} dans un match équilibré. |
| « On se fait tuer en contre. » | On ne sait pas : {{contre_but}}. Trop peu de buts en contre. |
| « Ça se paie dans le temps additionnel. » | Aucun signe, mais c'est peu précis : {{additionnel}}. |
| « {{h3_marque_n}} contre {{h3_encaisse_n}}, c'est banal. » | Oui. Des équipes de même force auraient fait {{att_marque}} et {{att_encaisse}}. Dominer une heure sans marquer ne change donc rien de visible. |

## Les objections de méthode

| On nous dit | On répond |
| --- | --- |
| « Minute par minute, c'est artificiel. » | **Critique en partie fondée.** Par fenêtres de 10 minutes, on trouve {{fenetres}} : une hausse de {{limite}} n'y est pas tout à fait exclue. C'est le découpage le plus favorable à l'adage. Sans découpage privilégié, on trouve {{glissantes}}, et {{faux_bas}} à {{faux_haut}} des mondes simulés sans effet montent aussi haut. |
| « Votre test ne pouvait pas conclure. » | **Critique fondée.** Dans des matchs simulés sans aucun effet, il répond « non concluant » dans {{simu_bas}} à {{simu_haut}} des cas. En revanche, sur {{mondes_110}} mondes simulés où l'effet vaut vraiment 1,10, aucun ne donne un chiffre aussi bas que le nôtre. |
| « Le verdict tient à un cheveu. » | **Critique fondée.** Une fois corrigé le biais connu de notre méthode, il devient « {{verdict_corrige}} » (pas d'effet qui compte). Avec les xG non recalibrés aussi : {{xg_bruts}}. |
| « À 0-0, gâcher et dominer sont le même chiffre. » | **Critique fondée.** À 0-0, le résultat est très imprécis : {{zero}}. L'essentiel de l'information vient d'après le premier but. |
| « Personne ne gâche 1 xG d'un coup. » | **Critique fondée.** Une équipe n'a plus de 1 xG gâché que dans {{rare}} des minutes. L'effet « pour 1 xG » vient surtout de quantités plus petites. |
| « H2 donne raison à l'adage. » | Non. Après un but, le jeu s'arrête {{arret}} secondes (médiane, StatsBomb). En tenant compte de ce temps perdu, l'écart tombe à environ {{h2_corrige}}. Calcul approximatif, décidé après avoir vu H2. |
| « Un autre modèle de xG dirait autre chose. » | Non : sur les mêmes {{communs}} matchs, Understat donne {{us15}} et StatsBomb {{sb15}}. |
| « Cela dépend du championnat. » | Aucun ne se détache : de {{ch_bas}} à {{ch_haut}}. |
| « L'effet change avec les saisons. » | Il était plus bas avant 2020. L'écart reste compatible avec le hasard (p = {{stabilite_p}}), et on ne sait pas l'expliquer. |
| « Prenez toutes les saisons. » | Sur {{dix_saisons_matchs}} matchs : {{dix_saisons}}. Encore moins favorable à l'adage, mais les trois saisons ajoutées ont servi à choisir la méthode. |
| « Refaites-le sur d'autres matchs. » | Sur {{nouveaux_matchs}} matchs de 2024/25 jamais regardés : {{nouveaux}}. Compatible, mais trop peu pour confirmer. |
| « Vos analyses annexes n'ont jamais été testées. » | **Critique fondée**, et réparée. Un chiffre était faux : l'équipe dominée marque dans {{cours_domine}} des cas en 10 minutes, pas 10,6 %. |

## Ce qui reste sans réponse

- **Les expulsions**, absentes d'Understat.
- **Le placement des joueurs** : nos données ne disent pas combien de défenseurs étaient restés derrière.
- **Aucune relecture extérieure.** Le protocole n'a pas été déposé chez un tiers : ses dates sont celles de nos propres commits.

---

*Données : Understat, via worldfootballR_data ; StatsBomb Open Data. Les analyses et conclusions sont les nôtres, pas celles de StatsBomb. Fichier généré par `python -m src.rapport`.*

<a href="https://github.com/statsbomb/open-data"><img src="assets/logos/statsbomb_fond_clair.png" alt="Logo Hudl StatsBomb" width="220"></a>
