# 🥣 NutriSim — Nutritional Similarity Recommendation System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Autoencoder-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/License-CC%20BY--NC--ND%203.0-lightgrey" />
</p>

<p align="center">
  <strong>Trabajo Final de Máster · Bioinformática y Bioestadística · UOC 2026</strong><br>
  Aracelli Salinas Venegas · Tutora: Romina Astrid Rebrij
</p>

---

## ¿Qué hace este proyecto?

Comparación sistemática de **9 combinaciones** de representación y clustering (z-score, PCA y autoencoder × K-Means, jerárquico y HDBSCAN) sobre **11.608 observaciones** y 8 variables numéricas, y qué ocurre cuando las métricas internas se contrastan con el dominio. El caso de estudio es la similitud nutricional entre cereales del catálogo USDA.

El resultado es **NutriSim**, una app que recibe un producto y devuelve sus **10 vecinos más cercanos** (k-NN), con su perfil nutricional y su Nutri-Score.

> **Hallazgo central:** una buena métrica interna no garantiza que el resultado tenga sentido en el dominio. La mejor configuración por Silhouette y Davies-Bouldin fue HDBSCAN + PCA (0,556 y 0,515). El autoencoder obtuvo las mejores métricas con K-Means (Silhouette 0,515) y con el jerárquico (0,375), pero cayó a 0,130 con HDBSCAN, y sus vecinos pueden ser incoherentes: para unos *Bran Flakes* con 16,4 g de fibra y 246 mg de sodio, el primer sustituto tiene 12,5 g de fibra y 0 mg de sodio. Por eso el sistema final usa los datos normalizados, y por eso la validación cualitativa es imprescindible.

---

## 🚀 Lanzar NutriSim

```bash
git clone https://github.com/aracellipsv/TFM-similitud-nutricional.git
cd TFM-similitud-nutricional

conda env create -f environment.yml
conda activate tfm-cereales

# Ejecutar desde la raíz del repositorio
streamlit run nutrisim_app.py
```

**Demo recomendada:** busca `SPECIAL K HOT CEREAL` → selecciona Cinnamon Raisin (Nutri-Score C) → observa que 7 de las 10 recomendaciones tienen Nutri-Score B.

---

## 📊 Resultados principales

| Métrica | Resultado |
|---|---|
| Dataset final | **11.608 productos** de cereales USDA |
| Representación seleccionada | Normalización z-score (8 variables) |
| Mejor clustering global | HDBSCAN + PCA · Silhouette = **0,556** |
| Clustering sobre la representación seleccionada | HDBSCAN + Normalizado · Silhouette = **0,542** |
| Tiempo de respuesta k-NN | **< 1 ms** por consulta |
| Nutri-Score calculado | **100%** del catálogo |
| Tendencia al agrupamiento | Hopkins H ≥ **0,985** en las 3 representaciones |

### Comparación de las 9 configuraciones

| Algoritmo | Representación | Silhouette | Davies-Bouldin |
|---|---|:---:|:---:|
| K-Means k=2 | Normalizado | 0,340 | 1,437 |
| K-Means k=2 | PCA | 0,357 | 1,317 |
| K-Means k=2 | Autoencoder | 0,515 | 0,684 |
| Jerárquico n=5 | Normalizado | 0,258 | 1,202 |
| Jerárquico n=5 | PCA | 0,242 | 1,407 |
| Jerárquico n=5 | Autoencoder | 0,375 | 0,775 |
| HDBSCAN ✅ | Normalizado | 0,542 | 0,537 |
| **HDBSCAN** | **PCA** | **0,556** | **0,515** |
| HDBSCAN | Autoencoder | 0,130 | 0,998 |

**Negrita:** mejor valor de las métricas. ✅: representación que usa el sistema final.

![Silhouette y Davies-Bouldin de las 9 configuraciones](docs/comparacion_clustering.png)

---

## ⚠️ Limitaciones

- **Los clusters separan poco.** HDBSCAN + PCA encuentra solo 2 grupos, de 270 y 10.249 productos, y deja 1.089 (9,4 %) como ruido. El Silhouette alto refleja sobre todo la separación de ese grupo pequeño.
- **Las métricas no son del todo comparables entre configuraciones.** Cada una se calcula en su propio espacio (8, 5 o 3 dimensiones), y en HDBSCAN se excluye el ruido.
- **Hay perfiles repetidos.** 4.941 de los 11.608 productos (43 %) repiten los 8 valores de otro producto anterior, así que entre los 10 vecinos puede aparecer el mismo cereal en otro formato, a distancia 0. Esto también puede elevar el estadístico de Hopkins.
- **La validación cualitativa se basa en pocos ejemplos** (Cheerios, granola, Bran Flakes), no en una evaluación sistemática con expertos.
- **El autoencoder no fija semilla.** Al volver a ejecutar el notebook 03 cambian su espacio latente y sus métricas. Los resultados de la tabla corresponden a los archivos guardados en `data/processed/`.

---

## 🗂️ Estructura del repositorio

```
TFM-similitud-nutricional/
│
├── nutrisim_app.py                       # Aplicación Streamlit
├── environment.yml                       # Entorno con versiones fijadas
│
├── 📓 notebooks/
│   ├── 01_extraccion_datos.ipynb         # Extracción vía API USDA
│   ├── 02_preprocesamiento_eda.ipynb     # Limpieza y análisis exploratorio
│   ├── 03_representaciones.ipynb         # PCA y autoencoder
│   ├── 04_clustering.ipynb               # K-Means, jerárquico, HDBSCAN
│   └── 05_sistema_similitud.ipynb        # k-NN, Nutri-Score y evaluación
│
├── 🗃️ data/
│   ├── raw/cereales_raw.csv              # Datos crudos de la API USDA
│   └── processed/
│       ├── cereales_clean.csv            # Dataset limpio (11.608 productos)
│       ├── cereales_normalized.csv       # Datos normalizados z-score
│       ├── cereales_pca.csv              # Proyección PCA (5 componentes)
│       ├── cereales_autoencoder.csv      # Espacio latente autoencoder (3D)
│       ├── cereales_clustered.csv        # Dataset con la etiqueta de HDBSCAN + PCA
│       ├── cereales_final.csv            # Dataset con Nutri-Score calculado
│       └── resultados_clustering.csv     # Tabla comparativa 9 configuraciones
│
├── 🤖 src/
│   ├── scaler.pkl                        # StandardScaler ajustado
│   ├── knn_normalizado.pkl               # Modelo k-NN (espacio normalizado) ✅
│   ├── knn_pca.pkl                       # Modelo k-NN (espacio PCA)
│   ├── knn_autoencoder.pkl               # Modelo k-NN (espacio autoencoder)
│   └── encoder_model.keras               # Encoder del autoencoder entrenado
│
└── 📈 docs/                              # Figuras y visualizaciones generadas
```

---

## ⚙️ Reproducir el análisis

Con el entorno `tfm-cereales` ya activado:

```bash
jupyter notebook
```

Los datos ya están en `data/`, así que se puede empezar por el notebook 02 y seguir en orden hasta el 05. El 01 solo hace falta para volver a extraer los datos de la API del USDA (el catálogo cambia, así que el resultado no será idéntico) y necesita una clave:

```bash
echo "USDA_API_KEY=tu_api_key_aqui" > .env
```

---

## 💻 Uso del sistema k-NN

```python
import pandas as pd, joblib

df     = pd.read_csv('data/processed/cereales_final.csv')
scaler = joblib.load('src/scaler.pkl')
knn    = joblib.load('src/knn_normalizado.pkl')

COLS = ['Energy', 'Protein', 'Carbohydrate, by difference', 'Total lipid (fat)',
        'Fatty acids, total saturated', 'Fiber, total dietary', 'Total Sugars', 'Sodium, Na']

X_norm = scaler.transform(df[COLS].values)

# Buscar los 10 más similares a un producto
producto = df[df['description'].str.contains('SPECIAL K HOT CEREAL CINNAMON', case=False)].iloc[0]
idx = df.index.get_loc(producto.name)

distances, indices = knn.kneighbors([X_norm[idx]], n_neighbors=11)

print(f"Producto: {producto['description']} [{producto['nutriscore_grade']}]\n")
# Se excluye el propio producto por índice: puede haber otros a distancia 0
vecinos = [(d, j) for d, j in zip(distances[0], indices[0]) if j != idx][:10]
for i, (dist, rec_idx) in enumerate(vecinos, 1):
    rec = df.iloc[rec_idx]
    print(f"  {i}. [{rec['nutriscore_grade']}] {rec['description']} (d={dist:.3f})")
```

---

## 🛠️ Tecnologías

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.x-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

---

## 📄 Licencia

Este trabajo está sujeto a una licencia
[CC BY-NC-ND 3.0 España](http://creativecommons.org/licenses/by-nc-nd/3.0/es/) · © 2026 Aracelli Salinas Venegas