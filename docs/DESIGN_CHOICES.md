# Pourquoi ces choix techniques ?

## 1. Pourquoi une boucle d'agent écrite à la main plutôt que directement LangGraph ?

Un framework comme LangGraph est excellent en production, mais l'utiliser
directement sans comprendre ce qu'il automatise en dessous ne prouve rien à
un recruteur — ça prouve seulement qu'on sait lire une doc. Ce projet
implémente donc **la même logique deux fois** :

- `src/agent/core.py` : boucle ReAct-like écrite à la main. À chaque
  itération, on envoie l'historique + les specs d'outils au LLM ; s'il
  répond `stop_reason == "tool_use"`, on exécute les outils demandés et on
  réinjecte leurs résultats dans l'historique avant de redonner la main au
  LLM ; sinon, la réponse texte est finale et la boucle s'arrête. Un
  `max_steps` empêche une boucle infinie si le modèle n'arrive jamais à
  conclure.
- `src/agent/graph.py` : exactement la même logique, réimplémentée avec
  LangGraph (`StateGraph`, deux noeuds `agent`/`tools`, une arête
  conditionnelle qui route vers `tools` ou `END`).

**Ce que la comparaison montre concrètement** : LangGraph automatise la
gestion de l'état entre noeuds (`add_messages` reducer) et le routing
conditionnel — pas la logique métier elle-même, qui reste identique dans
les deux fichiers. En clair : LangGraph retire de la plomberie, pas de la
réflexion. Une fois qu'on a écrit la version maison, la valeur ajoutée du
framework devient évidente et mesurable, plutôt qu'une boîte noire qu'on
utilise par défaut.

**Compromis assumé** : la version maison ne gère pas nativement le
streaming, les checkpoints (reprise d'une exécution interrompue), ni la
visualisation du graphe — des fonctionnalités que LangGraph apporte
gratuitement et qui deviennent utiles à mesure que l'agent se complexifie
(plus de noeuds, de branches conditionnelles, de sous-graphes).

## 2. Deux niveaux de retry : mécanique (réseau) vs sémantique (correction de requête)

Le wrapper `Tool.run()` (`src/tools/base.py`) gère un retry **mécanique** :
relancer un appel identique après une erreur transitoire (timeout réseau,
rate limit), en supposant que retenter la même action peut suffire.

L'outil SQL (`src/tools/sql_tool.py`) a un deuxième niveau de retry,
**sémantique** : si la requête générée échoue (erreur de syntaxe, colonne
inexistante), l'erreur SQL exacte est renvoyée au LLM, qui génère une
nouvelle requête corrigée — ce n'est pas la même action rejouée, c'est une
action *différente* informée par l'échec de la précédente. Ce deuxième
niveau ne peut pas être générique (il dépend de la sémantique de l'outil),
d'où son implémentation spécifique dans `SQLQueryTool._run()` plutôt que
dans la classe de base.

## 3. Pourquoi séparer TransientToolError et PermanentToolError ?

Retenter une erreur permanente (SQL avec un mot-clé interdit détecté par
`validate_select_only`, expression arithmétique invalide) ne changera
jamais le résultat — c'est une erreur de contenu, pas de disponibilité.
La distinguer explicitement de `TransientToolError` évite de gaspiller des
appels API en boucles de retry inutiles, et permet un routage différent :
une erreur permanente déclenche directement le fallback (s'il existe) sans
passer par la politique de backoff exponentiel.

## 4. Sécurité de l'outil SQL : validation statique avant exécution

Un LLM peut halluciner ou être poussé (prompt injection dans une donnée
récupérée par un autre outil, par exemple) à générer une requête
destructrice. `validate_select_only()` ne fait donc **jamais confiance au
prompt système seul** ("ne génère que du SELECT") : elle vérifie
statiquement, via `sqlparse`, que la requête est un unique statement de
type SELECT, et rejette explicitement une liste de mots-clés interdits
(DROP, DELETE, UPDATE, INSERT, ATTACH, PRAGMA...) même s'ils apparaissent
dans une sous-requête ou un commentaire SQL. C'est une défense en
profondeur : le prompt réduit la probabilité qu'une requête dangereuse soit
générée, la validation statique garantit qu'elle ne serait de toute façon
jamais exécutée.

**Deuxième couche** : `_check_plausibility()` fait vérifier par un second
appel LLM si le résultat obtenu répond plausiblement à la question posée —
distinct de la validité SQL. Une requête peut s'exécuter sans erreur tout
en répondant à la mauvaise question (mauvais filtre `WHERE`, mauvaise
agrégation) ; c'est ce que cette vérification de plausibilité vise à
détecter avant de présenter le résultat à l'utilisateur.

## 5. Pourquoi deux mémoires distinctes (court terme / long terme) ?

- **Court terme** (`src/memory/short_term.py`) : l'historique brut de la
  conversation en cours, remis à zéro à chaque nouvelle session. Sert à ce
  que l'agent comprenne le fil de la conversation ("et pour la Belgique ?"
  après une question sur la France).
- **Long terme** (`src/memory/long_term.py`) : des faits persistés entre
  sessions (ex: préférences de l'utilisateur), stockés et retrouvés par
  similarité d'embeddings — réutilisation volontaire du même pattern que
  le retrieval du projet RAG (Chroma + sentence-transformers), pour
  montrer que ces deux projets partagent un socle technique cohérent
  plutôt que d'être des îlots isolés.

La distinction compte parce que les deux résolvent des problèmes différents
: la mémoire court terme répond à "de quoi parle-t-on *dans ce tour-ci*",
la mémoire long terme répond à "que sait-on de cet utilisateur/contexte
*au-delà* de cette conversation". Les fusionner en un seul buffer grandirait
indéfiniment et finirait par dépasser la fenêtre de contexte, ou diluerait
les faits durables au milieu du bruit conversationnel.

**Compromis assumé** : dans ce projet, `remember()` n'est pas appelé
automatiquement par l'agent — il faudrait un mécanisme supplémentaire
(un LLM qui décide quels faits valent la peine d'être retenus après chaque
session) pour que la mémoire long terme s'alimente sans intervention
manuelle. Ce n'est pas implémenté ici pour rester focalisé sur
l'orchestration outils, mais c'est documenté comme prochaine étape.

## 6. Pourquoi DuckDuckGo par défaut plutôt que Tavily uniquement ?

Le projet doit être exécutable par n'importe qui clonant le repo, sans
budget. DuckDuckGo (`duckduckgo-search`) ne nécessite aucune clé API.
Tavily est documenté comme alternative de meilleure qualité (résultats
déjà résumés, pensés pour un usage agentique) pour qui a une clé — et sert
aussi de démonstration du **fallback entre deux providers** : si le
provider configuré échoue, `WebSearchTool.fallback()` bascule
automatiquement sur l'autre, sans faire échouer tout le tour de l'agent.

## Ce que je ferais différemment en production

- Ajouter un mécanisme d'alimentation automatique de la mémoire long terme
  (résumé de session par un LLM, filtré pour ne garder que les faits
  durables).
- Streaming des réponses (LangGraph le permet nativement ; la version
  maison nécessiterait de refactorer `LLMClient.chat_with_tools`).
- Un vrai sandboxing d'exécution SQL (utilisateur DB en lecture seule côté
  base de données elle-même, pas seulement une validation applicative) —
  défense en profondeur supplémentaire au-delà de `validate_select_only()`.
- Logging structuré de chaque `StepTrace` vers un système d'observabilité
  (ex: LangSmith, ou un simple export JSON par session) pour du monitoring
  d'agent en continu, pas seulement une trace affichée en CLI.
