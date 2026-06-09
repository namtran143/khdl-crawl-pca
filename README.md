# KHDL Crawl + PCA Analysis

This is a small data science project for collecting quote data, preprocessing features and applying Principal Component Analysis (PCA) for dimensionality reduction.

The project was built as an academic data mining exercise and has been cleaned for GitHub portfolio use.

## Features

- Crawl quote data from `quotes.toscrape.com`.
- Clean missing values and handle outliers.
- Create numerical and categorical features from quote text, authors and tags.
- Apply PCA and generate visualization charts.
- Compare Random Forest regression performance before and after PCA using R² and RMSE.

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
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the scripts in order:

```bash
python 1.crawl.py
python 2.clean.py
python 3.pca.py
```

## Outputs

The main generated outputs are:

- `outputs/plots/pca_scree_plot.png`
- `outputs/plots/pca_scatter_2d.png`
- `outputs/tables/loadings_k_optimal.csv`
- `outputs/tables/metrics_comparison.csv`

## Notes

- The original local driver executable and course reference materials are not included in this GitHub version.
- The dataset included in this repository is small and used only for demonstration.
