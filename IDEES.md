# Idées

## « Le prix d'un raté » : la suite de l'étude sur l'adage

**Statut : idée, sondée le 22 décembre 2026 sur l'exploration seulement (2014/15 à 2016/17, 5 471 matchs).** Rien n'a été regardé sur 2017/18 à 2023/24 pour ces questions. Ces chiffres orientent le travail, ils ne sont pas publiables. Scripts du sondage : `data/external/coach.py` et `coach2.py` (locaux, non versionnés).

### La question
L'adage mélange deux choses : la **probabilité** d'encaisser et le **prix** d'un but encaissé. L'étude actuelle ne mesure que la première. Un coach vit la seconde.

### Ce que montre le sondage
Grosse occasion (xG ≥ 0,3, hors penalty) quand on mène d'un but, minutes 10 à 84. À minute, force, lieu et domination comparables :

| | Encaisse plus tard | Gagne le match |
| --- | --- | --- |
| Il marque le 2-0 | 42 % | 92 % |
| Il le rate (1 266 cas) | 40 % | 78 % |
| Pas de grosse occasion | 42 % | 76 % |

Parmi les équipes qui encaissent ensuite : 82 % gagnent quand même si elles avaient marqué, 45 % si elles avaient raté (chiffres bruts).

Prix d'un but en points, à force égale, et seuil de rentabilité (buts à marquer par but encaissé pour qu'une prise de risque soit rentable) :

| Minute | À égalité : gain / perte / seuil | En menant d'un but : gain / perte / seuil |
| --- | --- | --- |
| 60 | +1,06 / −0,81 / 0,76 (0,73 à 0,78) | +0,41 / −1,06 / 2,6 (2,3 à 3,0) |
| 75 | +1,34 / −0,90 / 0,67 (0,65 à 0,69) | +0,33 / −1,34 / 4,1 (3,5 à 4,7) |
| 85 | +1,61 / −0,95 / 0,59 (0,58 à 0,60) | +0,22 / −1,61 / 7,4 (6,5 à 8,6) |

### Hypothèses à fixer avant de regarder la confirmation
- **P1.** Rater le but du break change-t-il la probabilité d'encaisser ensuite ? (attendu : non, à ±10 % près)
- **P2.** Combien de points coûte ce raté, face à un but, puis face à l'absence d'occasion ?
- **P3.** Quelle part du coût vient du but manqué, et quelle part d'un éventuel danger en plus ?
- **P4.** Les équipes qui mènent d'un but en fin de match prennent-elles des risques rentables ? (seuil contre ratio buts marqués / encaissés observé)

### Pièges connus
- Avoir une grosse occasion signale un bon moment : « raté contre rien » reste biaisé en faveur du raté.
- Le tir marqué était souvent plus facile (0,51 xG contre 0,43) : contrôler le xG du tir.
- Le prix d'un but suppose que deux équipes de même force à des scores différents sont comparables.
- Expulsions absentes d'Understat ; enjeu du match inconnu (un nul suffit parfois).
- Les saisons de confirmation ont déjà servi pour l'adage : à dire dans le protocole.

### Autres pistes, par ordre d'intérêt
1. **La domination stérile** : possession et ballons dans la surface sans tir (StatsBomb), ce que le xG ne voit pas.
2. **Dix petites occasions ou deux grosses** : à xG égal, laquelle fait gagner le plus de points ?
3. **Le contre après une perte de balle haute** : combien de joueurs derrière le ballon ? Il faut des données de positions.
