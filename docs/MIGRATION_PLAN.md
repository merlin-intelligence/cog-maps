# Plan de migration : Streamlit → FastAPI + React

Objectif : remplacer l'interface Streamlit par une application web au rendu
professionnel et maintenable sur la durée : une API FastAPI et un front React en
TypeScript. Le cœur métier (ingestion, RAG, graphe, ontologie) ne change pas.

## Pourquoi React plutôt que HTMX

Les deux options donnent un bon rendu. React l'emporte sur les critères « qualité » et
« durée de vie » pour cette app :

- **Interfaces riches.** Les chats avec historique, l'application et l'annulation de
  changements d'ontologie, les graphes interactifs, le suivi de jobs en direct et les
  formulaires à plusieurs étapes sont plus simples à bien faire en React qu'avec des
  fragments HTML renvoyés par le serveur.
- **Écosystème.** Composants accessibles prêts à l'emploi (shadcn/ui + Radix),
  graphiques, visualisation de graphes, gestion des données serveur (TanStack Query).
  Peu de briques sont à écrire nous-mêmes.
- **Durabilité.** Une API typée (schémas Pydantic, OpenAPI) avec des types TypeScript
  générés : une modification côté API casse la compilation du front au lieu de casser
  l'écran en production. L'API pourra aussi servir à d'autres clients (scripts,
  intégrations).
- **Recrutement et contributions.** React + TypeScript est le standard le plus répandu.

Coût : deux bases de code (Python et TypeScript), un build Node, et une migration un
peu plus longue qu'en HTMX.

## Principes

1. **Le cœur ne bouge pas.** `cogmaps/core`, `graph`, `ontology`, `rag`, `qdrant`,
   `pipelines`, `connectors` n'importent pas Streamlit et restent tels quels.
2. **Migration page par page.** Streamlit (`:8501`) et la nouvelle app (`:8000`)
   tournent en parallèle jusqu'à la bascule. Chaque page migrée est utilisable seule.
3. **La logique sort des pages.** Ce qui vit aujourd'hui dans `pages/*.py` passe dans
   une couche `services/` testable. Les routes API sont minces : validation, droits,
   appel du service.
4. **La sécurité est vérifiée par l'API, à chaque requête.** Le droit d'accès à une
   collection, les droits admin et les chemins locaux sont vérifiés côté serveur.
   Ce que le front masque n'est jamais une protection.
5. **Le contrat API est la source de vérité.** Chaque route a des schémas Pydantic en
   entrée et en sortie, et les types TypeScript en sont générés.

## Stack cible

| Couche | Choix | Rôle |
|---|---|---|
| API | FastAPI + Pydantic v2, uvicorn | Routes JSON, schémas, OpenAPI |
| Langage front | TypeScript (strict) | |
| Build | Vite | Serveur de dev, build statique |
| Routage | React Router | Une URL par page et par onglet |
| Données serveur | TanStack Query | Cache, rechargement, polling des jobs |
| Composants | shadcn/ui (Radix) + Tailwind CSS | Composants accessibles, code dans le repo, thème par variables CSS |
| Formulaires | react-hook-form + zod | Validation côté client |
| Graphiques | Recharts ou ECharts | Remplacent matplotlib sur /analyze corpus/ |
| Graphes | vis-network (déjà dans `lib/`) via un composant React | Remplace les HTML pyvis |
| Types API | `openapi-typescript` + `openapi-fetch` | Client typé généré depuis l'OpenAPI |
| Tests front | Vitest + Testing Library ; Playwright pour les parcours clés | |
| Qualité | ESLint, Prettier, `tsc --noEmit` | |
| Node | **Node 24 LTS** (la machine de dev a Node 18, en fin de vie et trop ancien pour Vite) | Build uniquement, pas en production |

## Décisions à valider avant la phase 1

| # | Sujet | Proposition |
|---|---|---|
| D1 | Front | **React + TypeScript + Vite** (validé). |
| D2 | Design | Reprendre l'identité actuelle (palette crème/rouille, Playfair Display, DM Mono, cf. `cogmaps/ui/styles.py`) en tokens Tailwind et en thème shadcn. Faire valider 2 ou 3 écrans clés (layout, /ask/, /build ontology/) avant de migrer les pages. Une maquette Figma est possible mais pas obligatoire. |
| D3 | Authentification | **Cookie de session `HttpOnly`** avec un identifiant opaque, et sessions stockées côté serveur. Pas de JWT dans `localStorage` (exposé en cas de XSS). Front et API servis depuis la **même origine**, donc pas de CORS en production. |
| D4 | Processus | **Un seul worker uvicorn.** Les files de jobs, le modèle d'embedding sur GPU et la limitation des tentatives de connexion sont en mémoire du processus. Passer à plusieurs workers demanderait une vraie file (Redis/RQ) : hors périmètre. |
| D5 | Service du front | En production, FastAPI sert le build statique (`frontend/dist`) avec un fallback vers `index.html` pour le routage. Un seul service à déployer. nginx devant pour le HTTPS. |
| D6 | Langue de l'UI | Garder l'anglais actuel. Prévoir `react-i18next` dès le départ si une version française est envisagée. |

## État actuel

| Élément | Taille | Dépendance à Streamlit |
|---|---|---|
| `pages/` (7 pages) | ~2 960 lignes | Totale : à réécrire |
| `streamlit_app.py` | 63 lignes | Navigation + page d'accueil |
| `cogmaps/ui/components.py` | 491 lignes | Barre latérale, caches `st.cache_*`, singletons |
| `cogmaps/ui/auth.py` | 296 lignes | Hachage, base utilisateurs et droits : **réutilisables**. Formulaire de connexion et `st.session_state` : à réécrire |
| `cogmaps/ui/styles.py` | 213 lignes | CSS injecté : sert de base aux tokens du thème |
| `cogmaps/config.py` | 3 fonctions | Lecture de `st.secrets` en secours de l'environnement |
| `cogmaps/jobs/runner.py` | 1 import | Importe `get_embedder` depuis `cogmaps.ui.components` |
| `cogmaps/rag/llm_clients.py` | duck typing | Reçoit `SidebarState` (dataclass UI) |
| `cogmaps/graph/explorer.py` | sorties | Produit des fichiers HTML pyvis et un PNG matplotlib, pas des données |

Atouts existants : les jobs longs (ingestion, construction d'ontologie) tournent déjà
en arrière-plan avec un stockage SQLite (`JobStore`, `OntologyJobStore`) qui conserve
la progression et les logs. Il suffit de les exposer par l'API.


## Architecture cible

```
cogmaps/
  services/              # couche métier pour l'UI, aucun import web
    resources.py         # embedder, spaCy, stores, runners : singletons du processus
    cache.py             # cache TTL (remplace st.cache_data)
    backend.py           # lectures Qdrant/Oxigraph en cache
    settings.py          # LLMSettings (remplace SidebarState)
    ingest.py  ontology_jobs.py  (puis collections.py, corpus.py, graphs.py…)
  auth/
    users.py             # base utilisateurs, hachage, rate limit, droits (ex-ui/auth.py)
  api/
    app.py               # app FastAPI, middlewares, lifespan, service du front
    deps.py              # current_user, require_admin, require_collection_access
    sessions.py          # store de sessions côté serveur
    schemas/             # modèles Pydantic d'entrée et de sortie
    routers/             # auth, me, settings, collections, ask, graphs, corpus,
                         # ingest, jobs, ontologies, ontology_jobs
frontend/
  package.json  vite.config.ts  tsconfig.json
  src/
    api/                 # client généré depuis l'OpenAPI + hooks TanStack Query
    components/ui/       # composants shadcn (thème CogMaps)
    components/          # composants métier : ChatThread, JobProgress, GraphView...
    features/            # un dossier par page : ask/, manage/, ingest/...
    routes.tsx
    main.tsx
```

En dev : `uvicorn cogmaps.api.app:app --reload` (port 8000) et `npm run dev` (Vite,
port 5173, qui redirige `/api` vers 8000).
En production : `npm run build`, puis `uvicorn cogmaps.api.app:app --workers 1` sert
l'API sous `/api` et le front sous `/`.

## Phase 0 : découplage (aucun changement visible) — ✅ faite

But : que le cœur et les services ne dépendent plus de Streamlit. L'app Streamlit
continue de fonctionner à l'identique.

- [x] `cogmaps/services/resources.py` : `get_embedder`, `load_nlp`, `job_store`,
      `job_runner`, `ontology_job_store`, `ontology_job_runner`. Singletons de
      processus protégés par un verrou (une seule construction même en cas d'appels
      simultanés), au lieu de `st.cache_resource` et des singletons des pages.
- [x] `cogmaps/services/cache.py` : cache TTL maison, thread-safe, qui renvoie des
      copies comme `st.cache_data` (pas de nouvelle dépendance).
      `cogmaps/services/backend.py` : les lectures Qdrant/Oxigraph mises en cache et
      leurs invalidations (`clear_collection_caches`, `clear_oxigraph_caches`).
- [x] `cogmaps/jobs/runner.py` : importe `get_embedder` depuis `services.resources`.
- [x] `cogmaps/config.py` : plus d'import de Streamlit. `secret(name)` lit
      l'environnement, puis un ancien `.streamlit/secrets.toml` lu en TOML brut, avec
      un avertissement de dépréciation. Priorité unifiée : **l'environnement d'abord**
      (avant, la barre latérale et SharePoint privilégiaient `secrets.toml`).
      Documentation mise à jour.
- [x] `LLMSettings` (`services/settings.py`) remplace `SidebarState` côté cœur ;
      `build_llm_client` le prend en paramètre. `SidebarState.llm` fait le pont.
- [x] `cogmaps/auth/users.py` : comptes, hachage, rate limit, `authenticate`,
      `change_password`, droits et collections, avec le nom d'utilisateur en
      paramètre. `cogmaps/ui/auth.py` n'est plus qu'une couche de session Streamlit.
      `APP_USERNAME`/`APP_PASSWORD` peuvent maintenant venir de `.env`.
- [x] Logique sortie des pages : `services/ingest.py` (noms de fichiers sûrs,
      uploads, dossiers de téléchargement, soumission des jobs) et
      `services/ontology_jobs.py` (lancement des builds, merges, copies et
      reasoning ; ontologies disponibles). Les calculs de /analyze corpus/ étaient
      déjà dans `core/corpus_analysis.py`.
- [x] `graph/explorer.py` : `ExplorerArtifacts` expose `graph`, `methods_graph`
      (nœuds et arêtes) et `eigenvalues`. Les HTML sont produits à partir de ces
      données et restent identiques octet par octet.
- [x] Tests : `test_auth_users.py`, `test_services_core.py`, `test_services_jobs.py`,
      données du graphe ; `test_auth.py` et `test_llm_provider.py` adaptés.
- [x] CI GitHub Actions (`.github/workflows/ci.yml`) : `ruff` + `pytest`.

Critère de fin atteint : `grep -r streamlit cogmaps/ --include=*.py` ne trouve plus
rien hors de `cogmaps/ui/` (sauf la mention du fichier legacy `.streamlit/secrets.toml`
dans `config.py`).

Reste dans les pages jusqu'à leur migration : les caches propres à une page
(`_oxigraph_ttl`, `_pyvis_graph_html`, `_cached_explorer_html`…) et l'état de session
(conversations, curseurs de logs), qui seront refaits côté API en phase 2.

## Phase 1 : socle API + front — ✅ faite

**API**

- [x] Dépendances : `fastapi`, `uvicorn[standard]`, `python-multipart`.
- [x] `api/app.py` : routes sous `/api`, gestion d'erreurs au format JSON uniforme
      (`{"error": {"code", "message"}}`), journalisation via `logging_config`, service
      de `frontend/dist` avec fallback SPA.
- [x] Sessions côté serveur (`api/sessions.py`) : en mémoire, indexées par un
      identifiant aléatoire, expiration après 8 h d'inactivité (comme aujourd'hui).
      Cookie `HttpOnly`, `SameSite=Lax`, `Secure` en production. Nouvel identifiant à
      chaque connexion.
- [x] `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/me` (utilisateur,
      admin ou non). Rate limit existant, mise à niveau des anciens hachages.
- [x] Protection CSRF : en-tête personnalisé obligatoire (`X-CogMaps-CSRF`, jeton de
      session) sur toute requête qui modifie quelque chose.
- [x] Dépendances `current_user`, `require_admin`, `require_collection_access`.
- [x] **Comportement sans utilisateur configuré** : aujourd'hui l'accès est libre si
      `users.json` est vide. À conserver uniquement si `COGMAPS_DEV=1`. Sinon, refuser
      l'accès (fail closed).
- [x] `GET/PATCH /api/settings` : fournisseur et modèle LLM, device d'embedding ; hôte
      et port Qdrant modifiables par les admins seulement (protection SSRF actuelle).
      `GET /api/status` : état de Qdrant et d'Oxigraph.
- [x] Tests `TestClient` : connexion, expiration, CSRF, accès refusés (non connecté,
      non admin, collection d'un autre utilisateur).

**Front**

- [x] Initialiser `frontend/` : Vite + React + TypeScript strict, ESLint, Prettier,
      Vitest, Tailwind, shadcn/ui.
- [x] Thème : tokens (couleurs, typographie, espacements, rayons) tirés de
      `styles.py`, appliqués aux composants shadcn. Polices auto-hébergées.
- [x] Génération du client API (`npm run gen:api` depuis `/openapi.json`), plus un
      contrôle en CI que les types générés sont à jour.
- [x] Layout : navigation latérale (les 7 sections), en-tête (utilisateur,
      déconnexion, état des services), panneau **Réglages** (remplace la barre
      latérale Streamlit), notifications (toasts), pages d'erreur et 404.
- [x] Écran de connexion, redirection sur `401`, message clair à l'expiration.
- [x] Composants transverses du socle : `PageHeader`, `EmptyState`. Les autres
      (`CollectionPicker`, `DataTable`, `ConfirmDialog`, `JobProgress`, `ChatThread`,
      `LlmImpactsFooter`, `DownloadButton`) sont reportés en phase 2 et écrits avec la
      première page qui s'en sert, pour être conçus sur un vrai besoin.
- [x] Page d'accueil.
- [x] CI : `tsc`, lint, tests, build.
- [x] Validation du design (D2) sur l'accueil et le layout avant la phase 2.

Notes de réalisation :

- Lancement : `python -m cogmaps.api` (ou `cogmaps-web`), un seul worker ; sert
  l'API sous `/api` et `frontend/dist` sous `/`. Documentation interactive sur
  `/api/docs`. En développement : `npm run dev` dans `frontend/` (proxy `/api` vers
  le port 8000).
- Variables : `COGMAPS_DEV=1` (accès invité si aucun compte, avec les droits admin depuis la
  phase 2 : installation locale d'une seule personne ; cookie non `Secure`),
  `COGMAPS_COOKIE_SECURE`, `COGMAPS_HOST`, `COGMAPS_PORT`.
- Réglages par session (fournisseur, modèle, device, Qdrant pour les admins), comme
  dans la barre latérale Streamlit.
- Sections encore en Streamlit : marquées « soon » dans la navigation ; un lien vers
  l'ancienne interface s'affiche si `VITE_LEGACY_APP_URL` est défini au build.
- En-têtes de sécurité (CSP, `nosniff`, `X-Frame-Options`, `Referrer-Policy`),
  `Cache-Control: no-store` sur l'API.
- Contrat : `frontend/openapi.json` (généré par `python -m scripts.export_openapi`)
  et `src/api/schema.d.ts` (`npm run gen:api`) ; la CI échoue s'ils ne sont pas à jour.
- Tests : 33 tests d'API (`tests/unit/test_api.py`), 10 tests de composants (Vitest),
  parcours vérifié dans un navigateur headless (connexion, erreur, accueil, réglages,
  mot de passe, 404, mobile).

## Phase 2 : migration des pages

Ordre : de la plus simple à la plus complexe. Chaque page est validée en la comparant
avec la version Streamlit.

| Ordre | Page | Taille | Points d'attention |
|---|---|---|---|
| 1 | **/manage/** (`7_Manage.py`) — ✅ | S | Tableaux, confirmations de suppression, droits sur collections, ontologies et seeds. Sert à valider tout le modèle (API, types générés, Query, composants). |
| 2 | **/ask/** (`3_Chat.py`) ✅ | M | Appel LLM de plusieurs secondes : route `def` (threadpool) et état de chargement. **Streaming de la réponse en SSE** dès cette page si le client LLM le permet. Footer des impacts LLM, export. |
| 3 | **/explore graphs/** (`4_Graph_Explorer.py`) ✅ | M | Calcul long. Rendu **natif** du graphe avec vis-network à partir des données (cf. phase 0). Les onglets méthodes, valeurs propres et chunks deviennent des composants. Fichiers HTML et Excel toujours téléchargeables par une route authentifiée. |
| 4 | **/analyse corpus/** (`2_Corpus_Analysis.py`) — ✅ | M | L'API renvoie des données, les graphiques sont rendus côté front (types de documents, tailles, topics, quasi-doublons). Le nuage de mots reste une image générée côté serveur. Cache par collection. |
| 5 | **/enrich corpus/** (`1_Ingest.py`) — ✅ (envoi de fichiers seulement) | L | Upload multiple avec progression (`multipart`, limites de taille). Suivi des jobs par polling (`refetchInterval` 2 s) et logs incrémentaux via `after_rowid`. Chemins locaux réservés aux admins. **Google Drive OAuth** : voir les risques. SharePoint. |
| 6 | **/explore ontology/** (`5_Ontology_Explorer.py`) — ✅ (seeds déplacés sur /manage/) | L | Quatre onglets routés (ask, browse, SPARQL, seeds). La conversation (`SearchConversation`) est stockée côté serveur par session. Éditeur SPARQL avec coloration (CodeMirror). Explorateur d'ontologie : iframe dans un premier temps, version native en phase 4. |
| 7 | **/build ontology/** (`6_Ontology_Building.py`) — ✅ | XL | ~1 100 lignes, à découper en sous-pages : `/build`, `/merge`, `/edit`, `/reasoning`, `/backups`. Découverte de domaine et blueprint, chat d'édition avec application et annulation, sauvegardes et restauration, vue Turtle (CodeMirror en lecture seule) et vue graphe, impacts LLM rafraîchis toutes les 5 s. |

Pour chaque page :

- [ ] Schémas Pydantic, routes API, logique dans `services/`.
- [ ] Contrôle d'accès sur chaque route, et tests API (succès, refus, saisie invalide).
- [ ] Écrans React avec états de chargement, d'erreur et de liste vide.
- [ ] Tests de composants sur les parties à logique (chat, jobs, formulaires).
- [ ] Recette comparée avec la page Streamlit.
- [ ] Une PR par page.

Ajouter les tests Playwright au fil de l'eau, sur les parcours critiques : connexion,
question sur /ask/, lancement et suivi d'une ingestion, build d'une ontologie.

### Suivi

**1. /manage/ — ✅ faite.**

- Disposition voulue (retours du 17/12) : sous le choix de la collection, **Delete
  everything** en premier (collection, documents et ontologies), puis les documents
  **listés par nom** (dates d'ajout en colonne, filtre facultatif par jour d'ajout,
  suppression d'un document entier ou de son seul ajout du jour filtré), puis les
  ontologies une par une, et les seeds pour les admins.
- API : `GET /api/collections`, `GET /api/collections/{id}`,
  `GET /api/collections/{id}/documents` (inventaire par nom, avec les jours d'ajout ;
  mis en cache 60 s, vidé à chaque suppression),
  `DELETE /api/collections/{id}/documents?date=` (tout un jour),
  `DELETE /api/collections/{id}/documents/{filename}[?date=]` (un document, ou son
  ajout d'un jour), `DELETE /api/collections/{id}`,
  `DELETE /api/collections/{id}/ontologies/{ontology_id}`, `GET /api/seeds`,
  `DELETE /api/seeds/{id}` (admins). Logique dans `cogmaps/services/manage.py`.
- Le choix du modèle LLM n'apparaît dans l'en-tête que sur les pages qui s'en servent
  (/ask/, /explore ontology/, /build ontology/). Interface en anglais britannique.
- Plus sûr que la page Streamlit :
  - suppression refusée (409) si une ingestion ou un job d'ontologie tourne sur la
    collection ou l'ontologie (`has_active_job` dans les deux stores de jobs) ;
  - collection non supprimée si Oxigraph est injoignable (503) ou si la suppression de
    ses ontologies échoue (502) : avant, la collection partait et ses ontologies
    restaient orphelines, inaccessibles depuis l'interface ;
  - suppression d'une collection confirmée en tapant son nom ; collection et jour dans
    l'URL ; Qdrant injoignable signalé au lieu d'une liste vide.
- Les descriptions sous les titres de page prennent toute la largeur (retour du 18/12).
- Composants partagés créés : `CollectionPicker`, `DataTable` (TanStack Table v8 : tri,
  filtre, pagination), `ConfirmDialog` (saisie de confirmation, reste ouvert en cas
  d'erreur).

**2. /ask/ — ✅ faite.**

- API en deux temps, pour montrer les références avant la réponse :
  `POST /api/ask` (recherche par similarité et par graphe, renvoie les références et
  un identifiant de question gardé dans la session, 10 au plus) puis
  `POST /api/ask/{id}/answer` (rédaction par le LLM, **en streaming SSE** : événements
  `delta`, puis `done` ou `error`, typés dans le contrat OpenAPI). `GET /api/llm-calls?page=ask`
  alimente le footer des impacts. Logique dans `cogmaps/services/ask.py` ;
  `rag/pipeline.py` découpé en `retrieve_context`, `build_context` et
  `generate_answer` ou `stream_answer` (Streamlit garde `answer_question`).
- Modèle LLM vérifié **avant** la recherche (409 avec un message propre au
  fournisseur) ; modèle d'embedding et spaCy préchargés en tâche de fond au démarrage
  de l'API, qui démarre toujours vite.
- Front : réponse rendue en Markdown (sans HTML brut), citations `[n]` cliquables qui
  font défiler jusqu'à la référence et la mettent en évidence ; références avec score
  de similarité, méthodes de graphe et passages laissés hors contexte ; copie et
  téléchargement avec références ; nouvel essai en cas d'échec ; footer des impacts
  (EcoLogits). La page et le rendu Markdown sont chargés à la première visite
  (route `lazy`, bloc `markdown` séparé).
- Streaming : `stream_completion_with_retry` (`core/llm_impacts.py`) ne retente qu'avant
  le premier morceau, et enregistre les impacts en fin de flux, même interrompu
  (l'usage vient du dernier morceau, sinon litellm compte les jetons) ; blocs
  `<think>` filtrés au fil de l'eau ; quitter la page ferme la connexion, ce qui
  arrête le modèle. Une réponse qui échoue en cours de route n'est pas gardée.
- Chaque question reste indépendante,
  comme dans Streamlit ; les échanges s'empilent sur la page, le plus récent en haut.

**3. /explore graphs/ — ✅ faite.**

- API : `POST /api/graphs` (collection et prompt) lance `GraphExplorer` et renvoie les
  deux graphes en données (nœuds, arêtes, couleurs, tailles), les valeurs propres, les
  passages classés et les couleurs des documents et des méthodes. Une collection vide
  est refusée (409). Les fichiers produits (graphes HTML, valeurs propres en PNG,
  analyse, données Excel) sont lus en mémoire, puis leur dossier temporaire est
  supprimé ; la session garde ceux des 5 dernières explorations pour
  `GET /api/graphs/{id}/files/{kind}` (pièce jointe). Logique dans
  `cogmaps/services/graphs.py`.
- Front : rendu **natif** des graphes avec vis-network (la bibliothèque de pyvis),
  mêmes réglages physiques que la page Streamlit, mise en page reproductible, physique
  arrêtée une fois stabilisée ; un clic sur un nœud affiche son passage dans un
  panneau ; légendes par document ou par méthode. Valeurs propres en graphique SVG
  natif (survol, zone « near zero », vue tableau) ; passages classés par consensus
  avec thèmes ; menu de téléchargement. La page et vis-network (bloc `graph`, 160 Ko
  gzip) sont chargés à la première visite.
- À améliorer si besoin : les passages isolés sont repoussés loin du groupe principal,
  ce qui rapetisse le graphe à l'ajustement (même comportement que pyvis).

**4. /analyse corpus/ — ✅ faite.**

- API : `GET /api/collections/{id}/analysis` renvoie l'inventaire (formats), les
  statistiques de taille, la longueur de chaque document, les topics (k-means sur les
  embeddings, k choisi par silhouette, nom de chaque cluster et coordonnées ACP de
  chaque document) et les quasi-doublons (cosinus ≥ 0,99) ;
  `GET /api/collections/{id}/analysis/wordcloud` renvoie le nuage de mots en PNG à fond
  transparent, mise en page reproductible. Analyse et image mises en cache 2 min par
  collection, cache vidé à chaque suppression. Même plafond de documents que Streamlit
  (`max_analysis_documents`), signalé sur la page. Logique dans
  `cogmaps/services/corpus.py`.
- Front : graphiques SVG natifs dessinés à leur taille réelle (texte lisible sur
  mobile), avec survol et vue tableau pour les tailles ; carte des topics en points
  neutres, le cluster choisi dans la liste ressort en couleur (20 clusters ne peuvent
  pas avoir chacun une couleur distincte) ; liste des documents de chaque cluster ;
  barres au lieu du camembert des formats.
- Les topics demandent au moins 3 documents avec embeddings : en dessous, la section
  l'explique au lieu d'afficher un graphique vide.

**5. /enrich corpus/ — ✅ faite, envoi de fichiers seulement.**

- API : `GET /api/ingest/options` (formats, limite d'envoi, OCR, droits),
  `POST /api/ingest/uploads` (multipart ; taille vérifiée sur `Content-Length` avant
  lecture du corps, puis à l'écriture ; limite `MAX_UPLOAD_MB`, 500 Mo par défaut),
  `POST /api/ingest/resume` (reprise depuis l'historique),
  `GET /api/ingest/collections/{id}` (dernier job, reprise possible) et
  `GET /api/ingest/jobs/{id}?after=` (statut et nouvelles lignes de log en une requête).
  Écriture dans une collection : la sienne, ou une publique pour les admins ; job d'un
  autre utilisateur : 404. Un seul job à la fois par collection (409). Logique dans
  `cogmaps/services/ingest.py`.
- Le runner vide les caches de lecture des collections à la fin de chaque job : les
  autres pages voient les nouveaux documents sans attendre.
- Front : destination (collection existante ou nouvelle, publique pour les admins),
  dépôt de fichiers avec liste, formats refusés signalés et progression de l'envoi,
  reprise ; suivi du job par
  polling toutes les 2 s avec barre de progression et log ; un job en cours sur la
  collection est repris en arrivant sur la page (identifiant dans l'URL).
- Retirés pour simplifier (décision du 18/12) : les dossiers du serveur (chemins
  saisis ou fichier de chemins, réservés aux admins dans Streamlit), Google Drive et
  SharePoint. Les connecteurs (`cogmaps/connectors/`) restent dans le code ; s'ils
  reviennent : téléchargement en job d'arrière-plan, et pour Drive le flux OAuth web
  (voir les risques) ou un compte de service.

**6. /explore ontology/ — ✅ faite ; les seeds sont passés sur /manage/.**

- Trois onglets routés (`?ontology=collection/id&tab=ask|browse|sparql`), Ask par
  défaut, dans une barre pleine largeur (retour du 18/12). Une ontologie se lit via sa collection : `GET /api/ontologies` (celles des
  collections visibles, les siennes d'abord), puis 404 pour une collection qu'on ne voit
  pas. Logique dans `cogmaps/services/ontologies.py` et
  `cogmaps/services/ontology_search.py`.
- **Ask** : conversation gardée côté serveur, par session et par ontologie (5 au plus).
  `POST /api/ontologies/{c}/{o}/conversation` lance l'agent dans un thread et diffuse sa
  progression en SSE (`log`, puis `done` avec le tour, ou `error`) ; fermer la page
  n'arrête pas l'agent, sa réponse est gardée et réapparaît au retour (`GET …/conversation`,
  interrogé toutes les 3 s tant qu'une question tourne). Une question à la fois (409),
  `DELETE …/conversation` pour repartir de zéro. Le modèle est celui de l'en-tête, pas de
  second choix sur la page (retour du 18/12) : `GET /api/ontology-search/model` dit s'il
  sait appeler des outils (pas `gpt-oss-120b` ni Ollama) et si sa clé API est là, sinon
  la page l'explique et la question est refusée (409). Impacts dans le footer
  (`page=ontology_explorer`). Sous chaque réponse : la partie de l'ontologie utilisée,
  dessinée **nativement** avec vis-network (`ontology_graph()` extrait de
  `build_pyvis_html`, avec ou sans voisins directs), les chunks (cités d'abord, les
  citations de la réponse sont cliquables) et la trace (requêtes SPARQL, appels d'outils).
- **Browse** : l'explorateur existant servi par
  `GET /api/ontologies/{c}/{o}/explorer` dans une iframe sandboxée (CSP `sandbox
  allow-scripts…`, sans accès à l'origine de l'app), téléchargement de la vue interactive
  complète en `.html` (`?download=true`, comme le bouton de Streamlit) et du Turtle,
  ouverture dans un nouvel onglet. vis-network vient toujours du CDN dans cette page : version
  native en phase 4.
- **SPARQL** : `POST /api/ontologies/{c}/{o}/sparql`, lecture seule, résultats en
  tableau (1 000 lignes au plus), booléen ou Turtle. **Plus sûr que Streamlit**, où une
  requête lisait tout Oxigraph, ontologies des autres utilisateurs comprises : la
  requête ne voit que le graphe de l'ontologie (`default-graph-uri` et
  `named-graph-uri`, qui priment sur `FROM`), et `SERVICE` est refusé (Oxigraph
  appellerait le serveur nommé). Les seeds ne peuvent pas être ajoutés au jeu de
  données : Oxigraph 0.5 ne garde qu'une valeur quand ces paramètres sont répétés.
  Éditeur en `textarea` (Ctrl+Entrée) ; CodeMirror reste possible plus tard.
- **Seeds**, sur /manage/ (admins) : chargement depuis un fichier ou une URL (http(s)),
  identifiant et format facultatifs, réindexation par seed ; tâche en arrière-plan,
  une à la fois, suivie par polling (`/api/seeds/file`, `/api/seeds/url`,
  `/api/seeds/{id}/reindex`, `/api/seed-tasks`) ; suppression d'un seed refusée pendant
  une tâche (409).

**7. /build ontology/** : une page, une collection modifiable et une ontologie
(ou « New ontology… » avec son nom), puis une barre d'onglets pleine largeur dont les
onglets s'appliquent à l'ontologie choisie en haut (retour du 18/12) : **Build** (l'étend ;
une ontologie fusionnée ou copiée n'est pas étendue), **Reasoning** dès qu'elle a du
contenu, **Merge** (la fusionne avec une
autre, de n'importe quelle collection visible, dans une nouvelle : on choisit l'autre,
laquelle des deux est la référence, et le nom), **Copy & edit** (la copie sous un nouveau nom pour la
modifier par chat ; pour une copie, l'onglet s'appelle **Edit** et ouvre le chat), dans cet ordre (retour du 18/12).
« New ontology… » ne propose que Build. L'onglet
affiché d'abord est celui de l'origine de l'ontologie. Pas d'onglet
Result (retour du 18/12) : un bouton « Open in Explore ontology », à côté du choix de
l'ontologie et sous chaque job terminé, ouvre son onglet Browse sur /explore ontology/.
Collection, ontologie et onglet dans l'URL. API sous `/api/build` (`routers/building.py`,
`services/building.py`), écriture réservée aux collections modifiables (403 sinon).
- **Build** : guidage du domaine, désactivé par défaut (retour du 18/12) : une case à
  cocher l'active, puis on choisit découvert par un LLM ou écrit à la main
  (découverte, blueprint modifiable, `GET/POST/PUT …/guidance…`), choix des documents
  (tous par défaut, filtre au-delà de 8), seeds à réutiliser, lancement
  (`POST …/builds`, 202, refusé si un job tourne déjà sur l'ontologie : 409). Le
  modèle est celui de l'en-tête.
- **Suivi des jobs** : `GET /api/build/jobs/{id}?after=` toutes les 2 s tant qu'il
  tourne, seules les nouvelles lignes du journal sont demandées ; journal téléchargeable ;
  à la fin, les ontologies et les sauvegardes sont relues. Le runner vide
  désormais les caches Oxigraph et Turtle à la fin de chaque job.
- **Reasoning** : options de Streamlit (doublons, orphelins, disjonction, inférences et
  leur revue, nombre de tours), résultat du dernier passage (compteurs et tableau des
  contrôles, avertissement si Pellet n'a pas pu tourner). **Sauvegardes** : liste,
  téléchargement du Turtle, restauration confirmée (`POST …/backups/{id}/restore`).
- Impacts LLM de l'ontologie sous la page, relus toutes les 5 s pendant un job.
- Le dossier du front est `src/pages/ontology-build/` : `build/` est ignoré par le
  `.gitignore` Python, et donc aussi par Tailwind, qui ne génère que les classes des
  fichiers suivis.
- **Merge** : l'ontologie choisie et une autre des collections visibles (l'une est la
  référence, l'autre fusionnée dedans), confiance minimale, modèle de l'en-tête (`POST …/merges`, 202 ; nom déjà pris :
  409). Résultat : entités fusionnées, liens de sous-classe ajoutés, correspondances non
  appliquées, problèmes du contrôle final, alignement en tableau et en SSSOM
  (`GET …/alignment`).
- **Copy & edit** : copie de l'ontologie choisie (`POST …/copies`), puis chat avec
  l'agent d'édition (`services/ontology_editing.py`) : une conversation par session et
  par ontologie, gardée côté serveur. Chaque opération (question, application, annulation)
  tourne dans un thread, la page interroge `GET …/chat` toutes les 1,5 s pendant qu'elle
  tourne et affiche son journal ; quitter la page ne perd rien. On coche les changements
  proposés à appliquer (sauvegarde avant), on peut annuler les derniers appliqués
  (restauration et réindexation). Appliquer ou annuler réserve l'ontologie : aucun job ne
  démarre dessus pendant ce temps, et inversement (409).

## Phase 3 : bascule

- [x] Build du front en CI (job `frontend` de `.github/workflows/ci.yml`).
- [x] Service uvicorn (`deploy/cogmaps-web.service.template` : 127.0.0.1:8000,
      1 worker, log `cogmaps-web.log`) et exemple nginx
      (`deploy/nginx-cogmaps.conf.example` : HTTPS, uploads de 520 Mo, timeouts de
      10 min, réponses streamées non bufferisées).
- [x] ~~Période d'observation avec Streamlit en secours~~ : sautée, l'historique git
      suffit pour revenir en arrière si besoin.
- [x] Supprimés : `streamlit_app.py`, `pages/`, `cogmaps/ui/`,
      `cogmaps.service.template`, la dépendance `streamlit`, le rendu pyvis des
      ontologies (`build_pyvis_html`, utilisé seulement par Streamlit) et les tests
      liés. `pyvis` reste : Explore graphs l'utilise. Le dossier local `.streamlit/`
      n'est pas suivi par git ; la lecture de `.streamlit/secrets.toml` reste en
      secours (dépréciée) tant que des déploiements n'ont pas tout passé dans `.env`.
- [x] Ménage : fonctions que seules les pages Streamlit appelaient (`answer_question`,
      `documents_for_date`, `save_uploads`, `api_key_for`, `ontology_sources`,
      `list_seed_ids`…), page d'attente « soon » du front et `VITE_LEGACY_APP_URL`.
      Le code des connecteurs Google Drive et SharePoint reste, en attendant leur
      retour dans l'interface.
- [x] Mettre à jour `README.md`, le guide d'installation (depuis coupé en `docs/INSTALLATION.md` et `docs/ONTOLOGY.md`)
      (lancement, sections, déploiement, passage depuis Streamlit, logs), les
      commentaires du code, `docs/CONTRIBUTING.md` et la description du paquet dans
      `pyproject.toml` (déjà à jour).

## Phase 4 : finitions (après la bascule)

- Streaming SSE sur les chats d'ontologie.
- Explorateur d'ontologie natif (remplace l'iframe).
- Persistance des conversations en SQLite, pour qu'elles survivent à un redémarrage.
- Accessibilité (audit des contrastes, navigation au clavier) et affichage sur tablette.
- Mode sombre, si souhaité (les tokens le permettent sans réécriture).

## Risques et points ouverts

| Risque | Impact | Mesure |
|---|---|---|
| **Google Drive OAuth** (sans objet tant que Drive est retiré de la nouvelle interface) : `connectors/gdrive.py` utilise `InstalledAppFlow.run_local_server` (ports 8080/8081), qui ouvre un navigateur **sur le serveur**. Ça ne marche que si l'app tourne en local. | Ingestion GDrive par OAuth impossible depuis un poste distant. | Passer au flux OAuth web (`google_auth_oauthlib.flow.Flow` avec une route de callback `/api/ingest/gdrive/callback`). Le mode compte de service n'est pas concerné. |
| État en mémoire (sessions, files de jobs, rate limit) | Perdu au redémarrage, incompatible avec plusieurs workers. | Un seul worker (D4). Les jobs ont déjà leur état en SQLite. Une session perdue oblige seulement à se reconnecter. |
| Requêtes longues (LLM, graphes) | Timeout du proxy, UI figée. | SSE ou état de chargement, timeouts nginx relevés. Au-delà d'environ 60 s, passer l'opération en job d'arrière-plan. |
| Contenu HTML injecté (pyvis, explorateur, Markdown des réponses LLM) | XSS. | Rendu Markdown sans HTML brut (`react-markdown` sans `rehype-raw`). Pas de `dangerouslySetInnerHTML` sur du contenu utilisateur ou LLM. HTML généré servi en iframe `sandbox`. En-tête CSP. |
| Deux bases de code | Plus d'outillage, compétences TypeScript nécessaires. | Types API générés, CI sur les deux côtés, conventions écrites dans `CONTRIBUTING.md`. |
| **Stores de jobs partagés pendant la cohabitation** — ✅ corrigé | Streamlit et l'API, lancés en même temps sur le même `user_data/`, partagent les bases des jobs. | Chaque job enregistre son processus propriétaire (`cogmaps/jobs/owner.py` : PID, et sous Linux `boot_id` et heure de démarrage, contre la réutilisation d'un PID). Un job en attente ou en cours n'est passé en `failed` que si ce processus n'existe plus, à l'ouverture du store et à chaque lecture de son statut, avec une ligne de log qui l'explique. Les jobs antérieurs, sans propriétaire, restent traités comme avant. |
| Divergence fonctionnelle pendant la migration | Une correction faite dans Streamlit est oubliée côté React. | Gel des évolutions fonctionnelles sur une page Streamlit dès que sa migration commence. |

## Ce qui ne change pas

Qdrant, Oxigraph, `docker-compose.yml`, OLAF, les modèles LLM et leur configuration,
le format de `user_data/users.json` et les bases SQLite des jobs. Pas de migration de
données.
