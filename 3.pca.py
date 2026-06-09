import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PROCESSED_FILE = "data/processed/quotes_processed.csv"
RAW_FEATURES_FILE = "data/processed/quotes_raw_features.csv"
PLOTS_DIR = "outputs/plots"
TABLES_DIR = "outputs/tables"


def evaluate_model(x, y, label):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    return {
        "Model": label,
        "R2": r2_score(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
    }


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    df_scaled = pd.read_csv(PROCESSED_FILE)
    x_raw_features = pd.read_csv(RAW_FEATURES_FILE)

    feature_columns = [col for col in df_scaled.columns if col not in ["Quote", "Length"]]
    x_scaled = df_scaled[feature_columns].fillna(0)
    y = df_scaled["Length"]

    pca_full = PCA(n_components=None)
    pca_full.fit(x_scaled)
    explained_variance_ratio = pca_full.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    k_90 = np.argmax(cumulative_variance >= 0.9) + 1

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio)
    plt.title("Scree Plot")
    plt.xlabel("Principal Component")
    plt.ylabel("Explained Variance Ratio")

    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker="o")
    plt.axhline(0.9, color="red", linestyle="--", label="90% Variance")
    plt.axvline(k_90, color="green", linestyle="--", label=f"k={k_90}")
    plt.title("Cumulative Explained Variance")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pca_scree_plot.png"), dpi=300)
    plt.close()

    k_optimal = min(max(k_90, 2), len(feature_columns))
    pca = PCA(n_components=k_optimal)
    x_pca = pca.fit_transform(x_scaled)

    pca_2d = PCA(n_components=2).fit_transform(x_scaled)
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(pca_2d[:, 0], pca_2d[:, 1], c=y, cmap="viridis", s=50, alpha=0.7)
    plt.colorbar(scatter, label="Quote Length")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA 2D Visualization")
    plt.savefig(os.path.join(PLOTS_DIR, "pca_scatter_2d.png"), dpi=300, bbox_inches="tight")
    plt.close()

    pc_names = [f"PC{i}" for i in range(1, k_optimal + 1)]
    loadings = pd.DataFrame(pca.components_.T, columns=pc_names, index=feature_columns)
    loadings.to_csv(os.path.join(TABLES_DIR, "loadings_k_optimal.csv"))

    results = [
        evaluate_model(x_raw_features.fillna(0), y, "Raw_Features"),
        evaluate_model(pd.DataFrame(x_pca, columns=pc_names), y, f"PCA_k{k_optimal}"),
    ]
    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(os.path.join(TABLES_DIR, "metrics_comparison.csv"), index=False)

    with open(os.path.join(TABLES_DIR, "loadings_latex.txt"), "w", encoding="utf-8") as f:
        f.write(loadings.head(10).to_latex())

    print(f"Components needed for 90% variance: {k_90}")
    print(f"Selected PCA components: {k_optimal}")
    print(metrics_df.to_markdown(index=False))

    if results[1]["R2"] < results[0]["R2"]:
        print("PCA reduced the feature dimension but also reduced prediction performance in this experiment.")
    else:
        print("PCA reduced the feature dimension while maintaining comparable prediction performance.")


if __name__ == "__main__":
    main()
