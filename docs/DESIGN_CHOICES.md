# Pourquoi ces choix techniques ?

## 1. Pourquoi une tâche d'extraction structurée plutôt qu'un chatbot support ?

Le fine-tuning apporte le gain le plus net et le plus **mesurable** sur des
tâches à sortie contrainte (JSON, classification, formats stricts), pas sur
la génération de texte libre — où la différence entre un bon prompt et un
modèle fine-tuné est plus difficile à quantifier objectivement.

Sur l'extraction structurée, on peut mesurer sans ambiguïté :
- si la sortie est un JSON valide (`json_validity_rate`)
- si elle respecte le schéma (`schema_compliance_rate`)
- si chaque champ est correct (`field_accuracy`)

Ce sont des métriques déterministes, pas des jugements subjectifs de
qualité — ce qui rend la comparaison avant/après honnête et défendable en
entretien technique.

**Alternative écartée** : génération de code dans un style spécifique. Plus
"impressionnante" visuellement, mais l'évaluation objective (respect d'un
style de code) est nettement plus difficile à automatiser sans un jugement
LLM subjectif en plus.

## 2. Pourquoi QLoRA plutôt que LoRA classique ou full fine-tuning ?

| Méthode | VRAM (modèle 3B) | Ce qu'on entraîne |
|---|---|---|
| Full fine-tuning | ~48GB+ (poids fp32 + états Adam) | 100% des paramètres |
| LoRA (poids en fp16/bf16) | ~14-16GB | ~0.5-1% des paramètres (adaptateurs) |
| **QLoRA (poids en 4-bit)** | **~8-10GB** | ~0.5-1% des paramètres (adaptateurs) |

QLoRA quantifie le modèle de base en 4-bit (NF4) et n'entraîne que des
adaptateurs LoRA en précision plus haute par-dessus — le modèle de base
gelé n'a donc pas besoin d'être stocké en fp16, ce qui divise la VRAM
nécessaire par ~2 par rapport à LoRA classique, avec une perte de qualité
généralement négligeable (< 1 point sur la plupart des benchmarks publiés
par l'article QLoRA original, Dettmers et al. 2023).

**Ce que ça permet concrètement** : fine-tuner un modèle 3B sur un GPU
grand public 24GB (RTX 4090) au lieu de nécessiter un A100 80GB loué en
cloud — un argument de coût direct pour un contexte de production avec
budget limité.

## 3. Pourquoi ces valeurs d'hyperparamètres LoRA (r=16, alpha=32) ?

- **Rang (r=16)** : contrôle la capacité des matrices low-rank ajoutées. Un
  rang trop faible (4-8) limite la capacité d'adaptation sur une tâche qui
  introduit un nouveau format de sortie (JSON structuré) assez différent de
  la distribution d'entraînement du modèle de base. Un rang trop élevé
  (64+) rapproche du full fine-tuning sans bénéfice supplémentaire pour une
  tâche de complexité modérée. 16 est le compromis standard recommandé pour
  ce type de tâche par la littérature QLoRA/PEFT.
- **Alpha = 2×r** : règle empirique largement utilisée (le ratio
  alpha/r détermine l'échelle effective de la mise à jour LoRA appliquée
  au forward pass) — alpha=32 avec r=16 donne un facteur d'échelle de 2,
  suffisant pour que l'adaptation soit notable sans déstabiliser
  l'entraînement.
- **target_modules sur attention + MLP** (pas seulement `q_proj`/`v_proj`) :
  des études d'ablation (notamment celle de l'article QLoRA) montrent qu'
  appliquer LoRA sur *tous* les projections linéaires (attention + MLP)
  donne un gain de qualité net par rapport à l'attention seule, pour un
  coût mémoire additionnel modeste.

## 4. Pourquoi comparer "base + few-shot" à "fine-tuné + zero-shot" plutôt que "base zero-shot" ?

Comparer le modèle de base en zero-shot serait un test injuste et peu
réaliste : personne ne déploierait un modèle non fine-tuné en zero-shot sur
une tâche d'extraction structurée en production — le few-shot prompting est
la pratique de référence pour ce cas d'usage sans fine-tuning. La
comparaison honnête est donc : *meilleure pratique sans fine-tuning*
(few-shot, 3 exemples) vs. *modèle fine-tuné* (zero-shot).

Cette comparaison met en évidence un deuxième axe de gain, souvent oublié :
le **coût en tokens de prompt**. Le few-shot ajoute plusieurs centaines de
tokens de contexte à chaque requête (les exemples), facturés à chaque appel
si servi via une API payante, ou consommant du débit GPU en self-hosted. Le
modèle fine-tuné n'a besoin d'aucun exemple dans le prompt — le gain n'est
donc pas seulement qualitatif, il est aussi économique à l'échelle.

## 5. Pourquoi un dataset de 12 exemples dans ce repo, et qu'est-ce que ça veut dire pour les résultats ?

Le dataset fourni est volontairement petit pour que **le pipeline complet
soit exécutable et lisible en quelques minutes**, y compris par quelqu'un
qui clone le repo sans budget GPU conséquent. Ce n'est pas représentatif
d'un run de production :

- 12 exemples ne suffisent pas à obtenir un gain net et stable sur toutes
  les catégories du schéma (plusieurs catégories n'ont qu'1-2 exemples).
- Pour un vrai déploiement, la recommandation standard sur ce type de tâche
  (classification + extraction structurée sur un modèle 3B) est de l'ordre
  de **200 à 500 exemples annotés**, avec une répartition équilibrée entre
  les catégories/priorités/actions du schéma.
- `src/dataset.py` inclut une fonction `dataset_stats()` justement pour
  repérer ce déséquilibre *avant* de lancer un entraînement coûteux.

Le fichier `results/comparison_report.TEMPLATE.json` documente le *format*
attendu du rapport de comparaison avec des ordres de grandeur indicatifs
tirés de runs QLoRA similaires publiés — pas un résultat mesuré sur ce
dataset de démonstration. Un vrai rapport (`results/comparison_report.json`,
généré par `src/evaluate.py`) doit être produit après un run sur un dataset
de taille suffisante avant de présenter des chiffres en entretien.

## 6. Pourquoi Qwen2.5-3B-Instruct comme modèle de base ?

- **Taille** : 3B est le point d'équilibre entre "assez de capacité pour
  suivre un format JSON complexe" et "fine-tunable sur un GPU 24GB en
  quelques dizaines de minutes" — un critère pratique pour un projet
  portfolio reproductible sans budget cloud important.
- **Support du function calling / JSON structuré** : la famille Qwen2.5 est
  entraînée avec une attention particulière au suivi d'instructions
  structurées, ce qui donne une meilleure baseline few-shot que d'autres
  modèles de taille comparable — un point de départ plus difficile à battre,
  donc un gain de fine-tuning plus significatif s'il est mesuré.
- **Licence** : Apache 2.0, sans restriction d'usage commercial (contrairement
  à Llama 3.2 qui nécessite d'accepter une licence communautaire sur Hugging
  Face) — plus simple à faire tourner par n'importe qui clonant le repo.

**Alternative testée en config** (`.env.example`) : Llama-3.2-3B-Instruct.
Comparable en taille, à tester si le style de sortie de Qwen ne convient pas
pour un domaine donné — le code n'a aucune dépendance dure à Qwen
spécifiquement (tout passe par `BASE_MODEL` en variable d'environnement).

## 7. Pourquoi deux chemins de déploiement (GGUF/Ollama et vLLM) ?

Ils répondent à deux besoins différents, documentés en détail dans
`scripts/deploy_vllm.md` :

- **GGUF + Ollama** : déploiement local/edge simple, un utilisateur ou un
  poste de travail, faible débit. Nécessite de fusionner l'adaptateur LoRA
  dans le modèle de base (`scripts/export_merged_model.py`) avant conversion.
- **vLLM + LoRA hot-swap** : déploiement serveur à fort débit, avec
  continuous batching et la possibilité de servir plusieurs adaptateurs
  différents sur un seul modèle de base chargé en mémoire — pas besoin de
  fusionner les poids.

Documenter les deux montre une compréhension du compromis edge/production,
pas seulement "ça marche sur ma machine".

## Ce que je ferais différemment en production

- Construire un vrai golden set de 300+ exemples annotés (idéalement à
  partir de tickets réels anonymisés, avec double annotation humaine sur un
  échantillon pour mesurer l'accord inter-annotateur).
- Ajouter une métrique de robustesse : tester le modèle fine-tuné sur des
  tickets *hors distribution* (autre langue, autre domaine produit) pour
  vérifier qu'il ne sur-apprend pas le style exact du dataset d'entraînement.
- Mettre en place un pipeline de ré-entraînement périodique si le schéma
  d'extraction évolue (nouvelles catégories métier) plutôt qu'un run figé.
- Ajouter des tests de non-régression automatiques sur le golden set avant
  chaque déploiement d'un nouvel adaptateur (CI/CD model).
