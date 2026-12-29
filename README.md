# 🥣 NutriSim — Nutritional Similarity Recommendation System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Autoencoder-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/License-CC%20BY--NC--ND%203.0-lightgrey" />
</p>

<p align="center">
  <strong>Master's Thesis · Bioinformatics and Biostatistics · UOC 2026</strong><br>
  Aracelli Salinas Venegas · Supervisor: Romina Astrid Rebrij
</p>

---

## What does this project do?

A systematic comparison of **9 combinations** of representation and clustering (z-score, PCA and autoencoder × K-Means, hierarchical and HDBSCAN) on **11,608 observations** and 8 numerical variables, and what happens when internal metrics are checked against the domain. The case study is nutritional similarity between cereals in the USDA catalog.

The result is **NutriSim**, an app that takes a product and returns its **10 nearest neighbors** (k-NN), with their nutritional profile and Nutri-Score.

> **Key finding:** a good internal metric does not guarantee that the result makes sense in the domain. The best configuration by Silhouette and Davies-Bouldin was HDBSCAN + PCA (0.556 and 0.515). The autoencoder had the best metrics with K-Means (Silhouette 0.515) and with hierarchical clustering (0.375), but dropped to 0.130 with HDBSCAN, and its neighbors can be incoherent: for a *Bran Flakes* product with 16.4 g of fiber and 246 mg of sodium, the first substitute has 12.5 g of fiber and 0 mg of sodium. This is why the final system uses the normalized data, and why qualitative validation is essential.

---

## 🚀 Run NutriSim

```bash
git clone https://github.com/aracellipsv/TFM-similitud-nutricional.git
cd TFM-similitud-nutricional

conda env create -f environment.yml
conda activate nutrisim

# Run from the root of the repository
streamlit run nutrisim_app.py
```

**Suggested demo:** search for `SPECIAL K HOT CEREAL` → select Cinnamon Raisin (Nutri-Score C) → 7 of the 10 recommendations have Nutri-Score B.

---

## 📊 Main results

| Metric | Result |
|---|---|
| Final dataset | **11,608 cereal products** from the USDA |
| Selected representation | Z-score normalization (8 variables) |
| Best overall clustering | HDBSCAN + PCA · Silhouette = **0.556** |
| Clustering on the selected representation | HDBSCAN + Normalized · Silhouette = **0.542** |
| k-NN response time | **< 1 ms** per query |
| Nutri-Score computed | **100%** of the catalog |
| Cluster tendency | Hopkins H ≥ **0.985** in all 3 representations |

### Comparison of the 9 configurations

| Algorithm | Representation | Silhouette | Davies-Bouldin |
|---|---|:---:|:---:|
| K-Means k=2 | Normalized | 0.340 | 1.437 |
| K-Means k=2 | PCA | 0.357 | 1.317 |
| K-Means k=2 | Autoencoder | 0.515 | 0.684 |
| Hierarchical n=5 | Normalized | 0.258 | 1.202 |
| Hierarchical n=5 | PCA | 0.242 | 1.407 |
| Hierarchical n=5 | Autoencoder | 0.375 | 0.775 |
| HDBSCAN ✅ | Normalized | 0.542 | 0.537 |
| **HDBSCAN** | **PCA** | **0.556** | **0.515** |
| HDBSCAN | Autoencoder | 0.130 | 0.998 |

**Bold:** best metric values. ✅: representation used by the final system.

![Silhouette and Davies-Bouldin for the 9 configurations](docs/clustering_comparison.png)

---

## ⚠️ Limitations

- **The clusters separate little.** HDBSCAN + PCA finds only 2 groups, of 270 and 10,249 products, and leaves 1,089 (9.4%) as noise. The high Silhouette mostly reflects how separate that small group is.
- **The metrics are not fully comparable across configurations.** Each one is computed in its own space (8, 5 or 3 dimensions), and HDBSCAN excludes noise points.
- **There are repeated profiles.** 4,941 of the 11,608 products (43%) repeat the 8 values of an earlier product, so the 10 neighbors may include the same cereal in another package size, at distance 0. This may also inflate the Hopkins statistic.
- **The qualitative validation relies on a few examples** (Cheerios, granola, Bran Flakes), not on a systematic evaluation with experts.
- **The autoencoder does not set a random seed.** Re-running notebook 03 changes its latent space and its metrics. The results in the table correspond to the files saved in `data/processed/`.
- **HDBSCAN cluster numbers are arbitrary.** Re-running notebook 04 can give practically the same groups with labels 0 and 1 swapped, so check which one is the large group before reading the cluster profiles.

---

## 🗂️ Repository structure

```
TFM-similitud-nutricional/
│
├── nutrisim_app.py                       # Streamlit application
├── environment.yml                       # Environment with pinned versions
│
├── 📓 notebooks/
│   ├── 01_data_extraction.ipynb          # Extraction via the USDA API
│   ├── 02_preprocessing_eda.ipynb        # Cleaning and exploratory analysis
│   ├── 03_representations.ipynb          # PCA and autoencoder
│   ├── 04_clustering.ipynb               # K-Means, hierarchical, HDBSCAN
│   └── 05_similarity_system.ipynb        # k-NN, Nutri-Score and evaluation
│
├── 🗃️ data/
│   ├── raw/cereals_raw.csv               # Raw data from the USDA API
│   └── processed/
│       ├── cereals_clean.csv             # Clean dataset (11,608 products)
│       ├── cereals_normalized.csv        # Z-score normalized data
│       ├── cereals_pca.csv               # PCA projection (5 components)
│       ├── cereals_autoencoder.csv       # Autoencoder latent space (3D)
│       ├── cereals_clustered.csv         # Dataset with the HDBSCAN + PCA label
│       ├── cereals_final.csv             # Dataset with the computed Nutri-Score
│       └── clustering_results.csv        # Comparison of the 9 configurations
│
├── 🤖 src/
│   ├── scaler.pkl                        # Fitted StandardScaler
│   ├── knn_normalized.pkl                # k-NN model (normalized space) ✅
│   ├── knn_pca.pkl                       # k-NN model (PCA space)
│   ├── knn_autoencoder.pkl               # k-NN model (autoencoder space)
│   └── encoder_model.keras               # Trained encoder
│
└── 📈 docs/                              # Generated figures
```

---

## ⚙️ Reproduce the analysis

With the `nutrisim` environment active:

```bash
jupyter notebook
```

The data is already in `data/`, so you can start at notebook 02 and continue in order to 05. Notebook 01 is only needed to extract the data from the USDA API again (the catalog changes, so the result will not be identical), and it requires a key:

```bash
echo "USDA_API_KEY=your_api_key_here" > .env
```

---

## 💻 Using the k-NN system

```python
import pandas as pd, joblib

df     = pd.read_csv('data/processed/cereals_final.csv')
scaler = joblib.load('src/scaler.pkl')
knn    = joblib.load('src/knn_normalized.pkl')

COLS = ['Energy', 'Protein', 'Carbohydrate, by difference', 'Total lipid (fat)',
        'Fatty acids, total saturated', 'Fiber, total dietary', 'Total Sugars', 'Sodium, Na']

X_norm = scaler.transform(df[COLS].values)

# Find the 10 products most similar to a given one
product = df[df['description'].str.contains('SPECIAL K HOT CEREAL CINNAMON', case=False)].iloc[0]
idx = df.index.get_loc(product.name)

distances, indices = knn.kneighbors([X_norm[idx]], n_neighbors=11)

print(f"Product: {product['description']} [{product['nutriscore_grade']}]\n")
# Exclude the product itself by index: others may also be at distance 0
neighbors = [(d, j) for d, j in zip(distances[0], indices[0]) if j != idx][:10]
for i, (dist, rec_idx) in enumerate(neighbors, 1):
    rec = df.iloc[rec_idx]
    print(f"  {i}. [{rec['nutriscore_grade']}] {rec['description']} (d={dist:.3f})")
```

---

## 🛠️ Technologies

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.x-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

---

## 📄 License

This work is licensed under
[CC BY-NC-ND 3.0 Spain](http://creativecommons.org/licenses/by-nc-nd/3.0/es/) · © 2026 Aracelli Salinas Venegas
