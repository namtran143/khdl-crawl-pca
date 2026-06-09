# KHDL Crawl + PCA Analysis

A small data science project that crawls quote data, cleans and preprocesses features, applies PCA for dimensionality reduction, and compares prediction performance before and after PCA.

## Features

- Crawl quotes from `quotes.toscrape.com`.
- Clean missing values and remove outliers.
- Create numerical and categorical features from quote length, rating, authors and tags.
- Apply PCA and generate scree plot and 2D visualization.
- Compare Random Forest regression performance on raw features and PCA features using R² and RMSE.

## Technologies

- Python
- requests, BeautifulSoup
- pandas, NumPy, SciPy
- scikit-learn
- matplotlib, seaborn

## Project Structure

```text
.
├── 1.crawl.py
├── 2.clean.py
├── 3.pca.py
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── plots/
│   └── tables/
├── docs/
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run scripts in order:

```bash
python 1.crawl.py
python 2.clean.py
python 3.pca.py
```

## Outputs

- `outputs/plots/pca_scree_plot.png`
- `outputs/plots/pca_scatter_2d.png`
- `outputs/tables/loadings_k_optimal.csv`
- `outputs/tables/metrics_comparison.csv`

## Notes

The original submission included a local `chromedriver.exe` and course materials. These files are not included in this GitHub version to keep the repository clean and lightweight.
