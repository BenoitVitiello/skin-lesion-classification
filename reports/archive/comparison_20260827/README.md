# Archive du 27 août 2026 — comparaison de deux modèles sur HAM10000

> Cette comparaison utilise le schéma 6. La calibration reposait sur un autre
> protocole que celui de l’évaluation et le meilleur modèle pouvait compter
> deux fois. Les chiffres ci-dessous documentent l’ancien protocole.
> Le [rapport du CNN avec vérification des prédictions](../cnn_20260831/README.md)
> décrit une expérience ultérieure distincte. La [nouvelle comparaison](../../paired_20261227/README.md)
> utilise le même protocole pour les deux modèles sur 30 époques chacun.

## Objet de la comparaison

Les deux expériences historiques utilisent le même jeu de test interne de 1 494 images.
Le CNN personnalisé obtient un meilleur rappel moyen sur les classes `mel`, `bcc` et
`akiec` après ajustement. EfficientNetB0 a la meilleure exactitude en sortie brute.
Ces observations sur un seul entraînement par modèle ne permettent pas de conclure
à la supériorité d’une architecture.

## Méthodes

### Données

Les deux runs comparés utilisent le même découpage sans chevauchement d'image ou de lésion : 6 979 observations d'entraînement, 1 542 de validation et 1 494 de test. Le contrôle historique ne fournit pas d'information exploitable sur un éventuel chevauchement patient. Les deux runs utilisent le seed 42, des images redimensionnées avec padding et une branche tabulaire.

### Modèles et inférence

| Modèle | Taille des images | TTA | Fichiers déclarés | Schéma |
|---|---:|---:|---:|---:|
| CNN personnalisé | 160 | 6 | 4 | 6 |
| EfficientNetB0 | 224 | 6 | 4 | 6 |

Dans l'ancien évaluateur, le meilleur modèle pouvait aussi être inclus parmi les checkpoints, ce qui donnait un ensemble déclaré de quatre fichiers alors que trois états uniques seulement étaient attendus. Le nouveau pipeline corrige ce défaut par déduplication SHA-256, mais les résultats historiques n'ont pas été recalculés.

### Métriques

Le champ historique `clinical_score` correspond au score de sélection suivant.

```text
sensitivity_weighted_score =
    0.50 × rappel moyen des classes malignes
  + 0.30 × macro-F1
  + 0.20 × balanced accuracy
```

Ce score de sélection est propre au projet. Dans les figures historiques, « classes malignes » désigne le groupe `mel`, `bcc`, `akiec`. Cette dernière catégorie est mixte. Ce regroupement ne définit pas un critère clinique validé. Une seule graine ne permet pas de mesurer la variabilité entre entraînements.

## Résultats

### Figure 1 — Résultats après ajustement

![Comparaison globale](figures/01_global_model_comparison.png)

| Métrique ajustée | CNN personnalisé | EfficientNetB0 | Meilleur |
|---|---:|---:|---|
| Exactitude | 0,725 | 0,724 | CNN, écart négligeable |
| Macro-F1 | 0,550 | 0,540 | CNN |
| Balanced accuracy | 0,621 | 0,588 | CNN |
| Rappel moyen des classes malignes | 0,702 | 0,617 | CNN |
| Score pondéré de sensibilité | 0,640 | 0,588 | CNN |
| Macro-AUC OVR | 0,933 | 0,935 | EfficientNetB0, écart négligeable |

Sur les sorties ajustées, le CNN offre le meilleur compromis pour l'objectif de sensibilité. L'écart d'exactitude entre les deux modèles n'est que de 0,13 point de pourcentage, tandis que l'écart de rappel moyen des classes malignes atteint 8,49 points.

### Figure 2 — Les classes rares restent le principal point faible

![Rappel par classe](figures/02_per_class_recall.png)

Le CNN est nettement meilleur sur `mel` (0,865 contre 0,613), `bkl` (0,452 contre 0,271), `bcc` (0,620 contre 0,557) et `df` (0,263 contre 0,211). EfficientNetB0 est meilleur sur `nv` (0,831), `akiec` (0,680) et surtout `vasc` (0,952). Les faibles rappels de `bkl` et `df` montrent que la performance globale masque encore des difficultés importantes sur les classes rares ou visuellement proches.

### Figure 3 — La pondération augmente la sensibilité au prix de l'exactitude

![Compromis exactitude-sensibilité](figures/03_accuracy_sensitivity_tradeoff.png)

Pour le CNN, l'ajustement augmente le rappel moyen des classes malignes de 15,10 points et le score pondéré de 7,58 points, mais réduit l'exactitude de 4,22 points. Pour EfficientNetB0, le rappel gagne 11,54 points et le score pondéré 4,49 points, avec une perte d'exactitude de 5,76 points.

La calibration probabiliste n'est pas uniformément améliorée. Pour le CNN, la NLL passe de 0,669 en sortie brute à 0,812 après ajustement et température, tandis que l'ECE passe de 0,073 à 0,030. Pour EfficientNetB0, la NLL passe de 0,624 à 0,748 et l'ECE de 0,044 à 0,040. La confiance moyenne est donc mieux alignée dans certaines zones, mais la qualité probabiliste globale mesurée par log-loss se dégrade.

## Limites de cette comparaison

Les deux modèles utilisaient une seule graine, sans intervalle de confiance ni
validation externe. La provenance logicielle est incomplète. Les valeurs sont
conservées telles qu’elles ont été calculées avec l’ancien ensemble et sa
calibration. Toute nouvelle comparaison doit dédupliquer les checkpoints et
calibrer exactement le prédicteur évalué.

## Reproduire les figures

Le [script](render_figures.py) lit les deux fichiers privés `test_metrics.json` du schéma 6.
Indiquer les dossiers des expériences d’origine avec `--cnn-dir` et `--efficientnet-dir`.
