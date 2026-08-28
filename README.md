# The North Face — Projet Machine Learning Non Supervisé

Analyse non supervisée du catalogue produits de The North Face (500 descriptions) pour deux usages
identifiés par le département marketing : un **système de recommandation** de produits similaires, et
une **restructuration du catalogue** par extraction de thèmes latents.

---

## 💼 Contexte business

The North Face, fondée en 1968, produit des vêtements, chaussures et équipements outdoor. Le
département marketing souhaite exploiter le machine learning pour augmenter les ventes en ligne :

- afficher une section « Vous pourriez aussi aimer… » sur chaque fiche produit ;
- challenger les catégories de navigation existantes avec des regroupements issus des données.

---

## 🎯 Objectifs et contraintes

| Partie | Objectif | Contrainte de l'énoncé | Résultat |
|---|---|---|---|
| 1 | Clustering DBSCAN sur matrice TF-IDF | métrique `cosine`, **10 à 20 clusters**, pas trop d'outliers | **20 clusters**, 13,4 % d'outliers |
| 2 | `find_similar_items(item_id)` + interface `input()` | retourner **une liste de 5 ids** du même cluster | liste de 5 ids, couverture 100 % |
| 3 | Topic modeling LSA (`TruncatedSVD`) | **10 à 20 topics**, matrice dans `topic_encoded_df` | 15 topics, 38,1 % de variance |

---

## 📊 Jeu de données

`data-thenorthface.csv` — 500 lignes, 2 colonnes (`id`, `description`).

- 417 références distinctes : **83 titres sont dupliqués** (déclinaisons de coloris ou de taille avec
  des descriptions quasi identiques). Ce doublonnage est traité dans le recommandeur.
- Descriptions de 416 à 3 540 caractères (médiane 1 046), contenant des balises HTML
  (`<br>`, `<b>`, `<li>`, `<ul>`), les caractéristiques techniques, la composition et le poids.

---

## 🛠️ Stack technique

```
pandas, numpy                      manipulation des données
spacy (en_core_web_sm)             tokenisation, stop words, lemmatisation
scikit-learn                       TfidfVectorizer, DBSCAN, TruncatedSVD, silhouette_score
matplotlib, seaborn, wordcloud     visualisation
joblib                             sauvegarde des artefacts
```

Versions figées dans `requirements.txt`. Python 3.8+.

---

## 🚀 Installation

```bash
git clone https://github.com/emelineroblot/jedha-thenorthface-project.git
cd jedha-thenorthface-project

pip install -r requirements.txt
python -m spacy download en_core_web_sm

jupyter notebook thenorthface_ml_analysis.ipynb
```

Le notebook s'exécute intégralement de bout en bout (`Restart & Run All`) : la cellule interactive
est bornée et détecte l'absence d'entrée standard, elle ne bloque donc jamais l'exécution.

---

## 📁 Structure du projet

```
jedha-thenorthface-project/
├── README.md
├── requirements.txt
├── data-thenorthface.csv              # dataset (500 produits)
├── thenorthface_ml_analysis.ipynb     # notebook principal
└── models/                            # artefacts générés par le notebook
    ├── products_labelled.csv          # id, titre, cluster, topic principal (versionné)
    ├── tfidf_vectorizer.joblib        # vectoriseur TF-IDF ajusté (non versionné)
    ├── dbscan.joblib                  # modèle de clustering (non versionné)
    └── lsa_model.joblib               # TruncatedSVD du topic modeling (non versionné)
```

> Seul `products_labelled.csv` est versionné : c'est le livrable lisible, il suffit à
> vérifier les résultats sans rien exécuter. Les trois `.joblib` sont des artefacts
> binaires régénérés par un `Restart & Run All`.

---

## 🔑 Démarche

### 1. Preprocessing

Nettoyage HTML → suppression de la ponctuation → tokenisation spaCy → stop words → lemmatisation →
TF-IDF (500 × 1000, unigrammes + bigrammes, `min_df=2`, `max_df=0.8`, sparsité 92,78 %).

Deux choix explicités dans le notebook parce qu'ils changent le résultat :

- **la lemmatisation précède le passage en minuscules** — le lemmatiseur spaCy s'appuie sur le POS
  tagging, sensible à la casse ;
- **les chiffres sont conservés** — le catalogue est structuré autour de gammes numérotées
  (`Cap 1/2/3`, `Merino 1/2/3`) et de compositions (`82 % nylon, 18 % élasthanne`). Les supprimer
  reviendrait à confondre `Merino 1` et `Merino 3`. Mesuré à paramétrage identique (`eps=0.55`,
  `min_samples=5`) : 20 clusters et silhouette 0,298 en les conservant, contre 23 clusters — hors de
  la fourchette imposée — et 0,280 en les supprimant.

### 2. Clustering DBSCAN

Les hyperparamètres ne sont pas fixés arbitrairement : le notebook trace une **courbe k-distance**
puis balaie une **grille `eps × min_samples`** (30 combinaisons), dont 8 respectent la contrainte
10–20 clusters. Le choix se justifie par trois critères simultanés :

| eps | min_samples | clusters | outliers | plus gros cluster | silhouette | verdict |
|---|---|---|---|---|---|---|
| 0.45 | 6 | 17 | **52,2 %** | 12,2 % | 0,551 | rejeté — trop d'outliers |
| **0.55** | **5** | **20** | **13,4 %** | **12,2 %** | **0,298** | **retenu** |
| 0.60 | 5 | 11 | 7,8 % | **58,6 %** | 0,171 | rejeté — cluster hégémonique |
| 0.60 | 2 | 18 | 1,4 % | **65,6 %** | 0,100 | rejeté — cluster hégémonique |

Le silhouette seul est trompeur : il récompense mécaniquement `eps=0.45`, qui écarte pourtant plus de
la moitié du catalogue. À l'inverse, au-delà de `eps=0.57` le graphe de densité percole et un cluster
unique absorbe jusqu'à 66 % des produits.

**Les 20 clusters obtenus correspondent à des catégories métier lisibles :**

| Cluster | Taille | Thème |
|---|---|---|
| 0 | 52 | Imperméables Deluge DWR (vestes, pantalons) |
| 1 | 21 | Bagagerie (sacs, sangles, compartiments) |
| 2 | 20 | Maillots de bain (82 % nylon / 18 % élasthanne) |
| 3 | 41 | Shorts et pantalons nylon |
| 4 | 43 | Sous-vêtements Gladiodor (anti-odeur) |
| 5 | 61 | T-shirts coton imprimés |
| 6 | 40 | Coton bio, pantalons canvas |
| 9 | 53 | Sweats et polaires |
| 10 | 23 | Protection solaire UPF |
| 11 | 9 | Chaussettes laine mérinos |
| 12 | 15 | Gamme Merino |
| 15 | 7 | Waders Watermaster |
| 19 | 6 | Casquettes et chapeaux |

### 3. Système de recommandation

`find_similar_items(item_id) -> list[int]` renvoie les ids de 5 produits du même cluster, avec trois
raffinements :

- **classement par similarité cosine** décroissante avec le produit source, au lieu d'une sélection
  arbitraire parmi les membres du cluster ;
- **dédoublonnage sur le titre**, pour ne pas proposer deux fois la même référence ;
- **repli sur la similarité globale** pour les 13,4 % de produits outliers *(extension hors énoncé,
  désactivable via `fallback_for_outliers=False`)*.

```
Produit consulté : ID 200 — Merino 1 graphic t-shirt  [cluster 12]
  1. ID 265 — Merino 1 t-shirt
  2. ID 260 — Merino 1 crew
  3. ID 201 — Merino 1 tank
  4. ID 266 — Merino 2 bottoms
  5. ID 269 — Merino 2 t-shirt
```

| Métrique | Valeur |
|---|---|
| Produits avec 5 recommandations | 466 / 500 (93,2 %) |
| Produits avec au moins 1 recommandation | 500 / 500 (100 %) |
| Couverture sans le repli outliers | 86,6 % |

Une interface `run_interactive_demo()` pilotée par `input()` permet de saisir un id et d'obtenir les
suggestions, conformément à l'énoncé.

### 4. Topic modeling LSA

`TruncatedSVD` à 15 composantes, matrice sauvegardée dans `topic_encoded_df` (500 × 15), 38,11 % de
variance expliquée.

**Point d'attention traité dans le notebook :** un `argmax` naïf sur la sortie de la SVD envoie 51,8 %
des produits sur le topic 0. La matrice TF-IDF n'étant pas centrée, la première composante capte la
*direction moyenne du corpus* — elle est positive pour les 500 documents et d'amplitude 3,4 fois
supérieure à la suivante. Ce n'est pas un thème. Le topic principal est donc déterminé sur les
composantes 1 à 14 ; le topic majoritaire ne pèse alors plus que 26,8 % du catalogue.

Les wordclouds de topics sont construits à partir des poids du modèle (`lsa_model.components_`) et
non des documents assignés : c'est la représentation fidèle du thème latent.

Thèmes principaux extraits :

| Topic | Mots-clés | Lecture |
|---|---|---|
| 1 | pocket, polyester, water, dwr, zipper | technique déperlant |
| 2 | organic, cotton, button, tencel | coton bio |
| 3 | merino, odor, control, gladiodor | anti-odeur / mérinos |
| 4 | 82 nylon, 18 spandex, coverage | maillots de bain |
| 7 | strap, shoulder strap, mesh, compartment | bagagerie |
| 8 | sun, 30 upf, sun protection | protection solaire |
| 12 | fleece, waterproof, microfiber, barrier | polaires et coupe-vent |

---

## 📈 Résultats

| Métrique | Valeur |
|---|---|
| Produits analysés | 500 (417 références distinctes) |
| Matrice TF-IDF | 500 × 1000, sparsité 92,78 % |
| Clusters DBSCAN | 20 |
| Outliers | 67 (13,4 %) |
| Plus gros cluster | 61 produits (12,2 %) |
| Score silhouette (cosine) | 0,298 |
| Couverture du recommandeur | 100 % (93,2 % avec 5 suggestions) |
| Topics LSA | 15 |
| Variance expliquée | 38,11 % |

---

## ⚠️ Limites assumées

1. **13,4 % d'outliers** — c'est le prix à payer pour éviter le cluster hégémonique. Tout paramétrage
   descendant sous 8 % d'outliers fait basculer 58 % du catalogue dans un groupe unique. Le repli sur
   la similarité globale ramène malgré tout la couverture du recommandeur à 100 %.
2. **Silhouette de 0,298** — modeste dans l'absolu, mais attendu sur du TF-IDF à 1000 dimensions et
   92,78 % de zéros, où les distances cosine sont toutes voisines.
3. **38 % de variance expliquée** — normal pour 15 composantes sur 1000 features creuses. C'est un
   indicateur de compression, pas de qualité des topics.
4. **Similarité purement textuelle** — ni prix, ni stock, ni catégorie officielle, ni comportement
   utilisateur n'entrent dans le modèle.
5. **Modèle statique** — DBSCAN n'a pas de méthode `predict` : tout nouveau produit impose de
   réentraîner le vectorizer et le clustering.

---

## 🚀 Pistes d'industrialisation

- **Court terme** — exposer `find_similar_items` derrière un endpoint `/recommend/{product_id}`,
  précalculer les listes hors ligne (le catalogue évolue peu), et **mesurer** l'impact par A/B test
  plutôt que de le postuler.
- **Moyen terme** — remplacer TF-IDF par des embeddings de phrases (Sentence-BERT) : la similarité ne
  dépendrait plus du vocabulaire exact, ce qui réduirait mécaniquement le nombre d'outliers. Combiner
  avec du filtrage collaboratif dès que des données de navigation sont disponibles.
- **Restructuration du catalogue** — les topics suggèrent des axes transverses aux catégories
  actuelles : matière (coton bio, mérinos, polaire), technologie (DWR, UPF, Gladiodor) et usage
  (bagagerie, bain). Un produit relevant de plusieurs axes, ils se prêtent mieux à un système de
  **filtres à facettes** qu'à un menu arborescent.

> Aucun objectif chiffré d'impact business (CTR, conversion, panier moyen) n'est avancé ici : sans
> baseline ni test, ce ne seraient que des suppositions. Ces métriques sont à établir lors de l'A/B
> test de mise en production.

---

## 📚 Références

- **DBSCAN** — Ester, M. *et al.* (1996), *A density-based algorithm for discovering clusters in large spatial databases with noise*
- **LSA / SVD tronquée** — Deerwester, S. *et al.* (1990), *Indexing by latent semantic analysis*
- **TF-IDF** — Salton, G. & Buckley, C. (1988), *Term-weighting approaches in automatic text retrieval*
- **Silhouette** — Rousseeuw, P. (1987), *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*
