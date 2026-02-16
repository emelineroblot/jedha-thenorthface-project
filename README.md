# The North Face - Projet Machine Learning Non Supervisé

## 🎯 Vue d'ensemble du projet

Ce projet applique des techniques de **machine learning non supervisé** pour analyser le catalogue e-commerce de The North Face. L'objectif est d'augmenter les ventes en ligne en implémentant deux solutions majeures :

1. **Système de recommandation de produits** - Suggérer des produits similaires aux utilisateurs basés sur les descriptions
2. **Restructuration du catalogue** - Extraire des thèmes latents pour améliorer la navigation et la catégorisation des produits

**Dataset** : 500 descriptions de produits du catalogue The North Face

---

## 💼 Contexte business

The North Face, fondée en 1968, est une entreprise américaine de produits de loisirs outdoor qui fabrique des vêtements, des chaussures et de l'équipement outdoor. Le département marketing souhaite tirer parti du machine learning pour :

- **Augmenter les taux de conversion** en affichant des recommandations de produits pertinentes
- **Améliorer l'expérience utilisateur** avec une meilleure organisation du catalogue
- **Challenger les catégories existantes** en utilisant des insights data-driven
- **Implémenter une section "Vous pourriez aussi aimer..."** sur les pages produits

---

## 📊 Jeu de données

**Source** : Catalogue de produits The North Face
**Format** : Fichier CSV (`data-thenorthface.csv`)
**Taille** : 500 produits

### Structure des données
```
id,description
1,"Active classic boxers - There's a reason why our boxers are a cult..."
2,"Active sport boxer briefs - Skinning up Glory requires enough..."
...
```

### Statistiques
- **Colonnes** : 2 (id, description)
- **Longueur des descriptions** : Varie de 200 à 2000+ caractères
- **Contenu** : Balises HTML, caractéristiques produits, détails des tissus, poids, origine

---

## 🛠️ Stack technique

### Bibliothèques principales
```python
# Traitement des données
pandas, numpy

# NLP & Traitement de texte
spacy (en_core_web_sm)
scikit-learn (TfidfVectorizer)

# Machine Learning
sklearn.cluster.DBSCAN
sklearn.decomposition.TruncatedSVD

# Visualisation
matplotlib, seaborn
wordcloud
```

### Environnement
- **Python** : 3.8+
- **Jupyter Notebook** : Pour l'analyse interactive

---

## 📁 Structure du projet

```
thenorthface_project/
├── README.md                          # Documentation du projet
├── Contexte_projet.txt                # Brief et exigences du projet
├── data-thenorthface.csv              # Dataset (500 produits)
├── thenorthface_ml_analysis.ipynb     # Notebook Jupyter principal
└── .gitignore                         # Fichier git ignore
```

---

## 🔑 Fonctionnalités clés

### 1. Pipeline de preprocessing de texte
- **Nettoyage HTML** : Suppression des balises `<br>`, `<b>`, `<li>`, `<ul>`
- **Normalisation** : Conversion en minuscules, suppression de la ponctuation
- **Tokenisation** : Tokenisation basée sur spaCy
- **Suppression des stop words** : Filtrage des mots vides anglais
- **Lemmatisation** : Réduction des mots à leur forme de base
- **Encodage TF-IDF** : Conversion du texte en vecteurs numériques (matrice 500×1000)

### 2. Clustering DBSCAN
- **Algorithme** : Density-Based Spatial Clustering of Applications with Noise
- **Métrique de distance** : Similarité cosine (optimale pour les données textuelles)
- **Paramètres** :
  - `eps=0.5` (distance maximale entre échantillons)
  - `min_samples=2` (taille minimale de cluster)
- **Résultat** : 64 clusters + 38 outliers

**Exemples de clusters** :
- **Cluster 0** : Sous-vêtements & base layers (boxers, bottoms)
- **Cluster 2** : Pantalons alpine
- **Cluster 3** : Vestes techniques (jkt, vest)
- **Cluster 33** : Collection Merino
- **Cluster 57** : Chemises Sol Patrol

### 3. Système de recommandation
- **Fonction** : `find_similar_items(item_id, n_recommendations=5)`
- **Logique** : Retourne 5 produits du même cluster
- **Taux de succès** : 92.4% (fonctionne pour tous les produits non-outliers)
- **Cas d'usage** : Section "Vous pourriez aussi aimer..." sur les pages produits

**Exemple** :
```python
# Entrée : Product ID 200 (Merino 1 graphic t-shirt)
# Sortie : 5 produits similaires
# → Merino 2 bottoms
# → Merino 3 pants
# → Merino 1 crew
# → Merino 2 bottoms
# → Merino 2 crew
```

### 4. Topic Modeling LSA
- **Algorithme** : Latent Semantic Analysis (TruncatedSVD)
- **Topics extraits** : 15 thèmes latents
- **Variance expliquée** : 37.60%
- **Résultat** : Distribution des topics pour chaque produit + assignation du topic principal

**Principaux topics découverts** :
| Topic | Mots-clés | Catégorie |
|-------|-----------|-----------|
| 0 | organic, cotton, shirt, recycled | Vêtements éco-responsables |
| 1 | pocket, polyester, water, dwr, zipper | Vêtements techniques imperméables |
| 3 | merino, wool, odor control | Collection Merino |
| 5 | nylon, sun protection, upf | Protection solaire |
| 7 | strap, shoulder, mesh | Sacs & équipement |
| 11 | fleece, waterproof, hood | Vestes polaires |

### 5. Interface de recommandation interactive
- **Entrée utilisateur** : ID de produit
- **Sortie** :
  - Détails du produit source
  - 5 produits similaires recommandés
  - Information sur le cluster
- **Sortie** : Taper 'quit' ou 'q'

---

## 🚀 Installation

### Prérequis
```bash
# Python 3.8 ou supérieur
python --version
```

### Étape 1 : Cloner le repository
```bash
git clone <repository-url>
cd thenorthface_project
```

### Étape 2 : Installer les dépendances
```bash
# Installer les packages requis
pip install pandas numpy scikit-learn spacy wordcloud matplotlib seaborn

# Télécharger le modèle anglais de spaCy
python -m spacy download en_core_web_sm
```

### Étape 3 : Vérifier l'installation
```bash
# Lancer Jupyter Notebook
jupyter notebook thenorthface_ml_analysis.ipynb
```

---

## 💻 Utilisation

### Option 1 : Exécuter l'analyse complète
Ouvrir `thenorthface_ml_analysis.ipynb` dans Jupyter et exécuter toutes les cellules séquentiellement.

### Option 2 : Utiliser le système de recommandation
```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
import spacy

# Charger les données
df = pd.read_csv('data-thenorthface.csv')

# Prétraitement & clustering (voir le notebook pour le pipeline complet)
# ...

# Obtenir des recommandations
recommendations = find_similar_items(item_id=200, n_recommendations=5)
print(recommendations)
```

### Option 3 : Mode interactif
Exécuter la cellule du système de recommandation interactif dans le notebook :
```python
# Entrée : 200
# Sortie :
# 📦 Vous avez choisi le produit ID 200 :
#    Merino 1 graphic t
#    Cluster: 33
#
# ✨ Produits similaires que vous pourriez aimer :
#    1. ID 266: Merino 2 bottoms
#    2. ID 270: Merino 3 pants
#    ...
```

---

## 📈 Résultats & Performance

### Clustering DBSCAN
| Métrique | Valeur |
|----------|--------|
| **Produits totaux** | 500 |
| **Clusters créés** | 64 |
| **Produits clusterisés** | 462 (92.4%) |
| **Outliers** | 38 (7.6%) |
| **Features TF-IDF** | 1000 |
| **Sparsité de la matrice** | 92.97% |

### Topic Modeling LSA
| Métrique | Valeur |
|----------|--------|
| **Topics extraits** | 15 |
| **Variance expliquée** | 37.60% |
| **Itérations du modèle** | 100 |

### Système de recommandation
| Métrique | Valeur |
|----------|--------|
| **Taux de succès** | 92.4% |
| **Couverture** | Tous les produits non-outliers |
| **Recommandations par requête** | 5 |
| **Temps de réponse** | < 100ms (estimé) |

### Visualisations produites
✅ Histogrammes de distribution des tailles de clusters
✅ Word clouds pour chaque cluster (64 au total)
✅ Word clouds pour chaque topic (15 au total)
✅ Matrice de confusion : Clusters vs Topics
✅ Graphique en barres de la distribution des topics

---

## 💡 Insights Business

### 1. Opportunités de restructuration du catalogue
Basé sur les 15 topics découverts, The North Face peut créer de nouvelles catégories de navigation :

**Structure de menu proposée** :
- 🧶 **Collection Merino** (Topics 3, 4) - Produits en laine, contrôle des odeurs
- ☀️ **Protection Solaire** (Topics 5, 8) - Vêtements UPF, essentiels d'été
- 🌱 **Organic & Éco** (Topics 0, 2) - Matériaux durables, recyclés
- 💧 **Imperméables Techniques** (Topics 1, 11) - DWR, polaires, vestes
- 🎒 **Accessoires & Sacs** (Topic 7) - Sangles, sacs, équipement

### 2. Stratégies de cross-selling
- **Bundles de produits** : Recommander des articles complémentaires (haut + bas de la même collection)
- **Campagnes saisonnières** :
  - Été : Mettre en avant le Topic 8 (Protection Solaire)
  - Automne/Hiver : Promouvoir le Topic 11 (Collection Polaire)
  - Toute l'année : Pousser le Topic 0 (Produits Organic/Éco)

### 3. Impact business attendu
| KPI | Actuel | Objectif 3 mois | Mesure |
|-----|--------|-----------------|--------|
| **Taux de clic recommandations** | Baseline | +20% | Événements GA sur recommandations |
| **Taux de conversion** | Baseline | +8% | Achat après clic sur recommandation |
| **Panier moyen** | Baseline | +10% | Valeur commande avec recommandations |
| **Temps sur le site** | Baseline | +15% | Durée de session |
| **Pages par session** | Baseline | +2 pages | Navigation pages produits |
| **Taux de rebond** | Baseline | -12% | Rebonds sur pages produits |

---

## 📚 Références

### Algorithmes & Techniques
- **DBSCAN** : Ester, M., et al. (1996). "A density-based algorithm for discovering clusters"
- **LSA/TruncatedSVD** : Deerwester, S., et al. (1990). "Indexing by latent semantic analysis"
- **TF-IDF** : Salton, G., & Buckley, C. (1988). "Term-weighting approaches"

### Documentation des bibliothèques
- [Documentation scikit-learn](https://scikit-learn.org/stable/)
- [Documentation spaCy](https://spacy.io/)
- [Documentation pandas](https://pandas.pydata.org/)
