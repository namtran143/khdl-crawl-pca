import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

RAW_FILE = "data/raw/quotes_raw.csv"
PROCESSED_DIR = "data/processed"
PROCESSED_FILE = os.path.join(PROCESSED_DIR, "quotes_processed.csv")
RAW_FEATURES_FILE = os.path.join(PROCESSED_DIR, "quotes_raw_features.csv")


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    df = pd.read_csv(RAW_FILE)
    df = df.dropna(subset=["Quote", "Author"])
    df["Rating"] = df["Rating"].fillna(df["Rating"].median())
    df["Length"] = df["Length"].fillna(df["Length"].median())

    z_scores = np.abs(stats.zscore(df[["Length", "Rating"]]))
    df_clean = df[(z_scores < 3).all(axis=1)].copy()
    print(f"Samples after outlier handling: {len(df_clean)}")

    df_clean["Log_Length"] = np.log1p(df_clean["Length"])
    df_clean["Tags_list"] = df_clean["Tags"].fillna("").str.split(", ")

    df_exploded = df_clean.explode("Tags_list")
    top_authors = df_clean["Author"].value_counts().head(10).index
    top_tags = df_exploded["Tags_list"].value_counts().head(5).index

    df_clean["Author_Grouped"] = df_clean["Author"].apply(lambda x: x if x in top_authors else "Other")
    df_processed = pd.get_dummies(df_clean, columns=["Author_Grouped"], prefix="Auth")

    df_processed["Tags_list"] = df_processed["Tags_list"].apply(
        lambda tags: [tag.strip() for tag in tags if tag.strip() in top_tags] if isinstance(tags, list) else []
    )

    df_processed = pd.get_dummies(
        df_processed.explode("Tags_list"), columns=["Tags_list"], prefix="Tag"
    ).groupby(level=0).sum(numeric_only=False)

    numeric_features = ["Log_Length", "Rating"]
    categorical_features = [
        col for col in df_processed.columns if col.startswith("Auth_") or col.startswith("Tag_")
    ]
    feature_columns = numeric_features + categorical_features

    x_raw = df_processed[feature_columns].fillna(0).copy()
    x = x_raw.copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", "passthrough", [col for col in x.columns if col not in numeric_features]),
        ]
    )
    x_scaled = preprocessor.fit_transform(x)

    df_scaled = pd.DataFrame(x_scaled, columns=feature_columns, index=df_processed.index)
    df_final = pd.concat([df_scaled, df_processed[["Quote", "Length"]]], axis=1)

    df_final.to_csv(PROCESSED_FILE, index=False)
    x_raw.to_csv(RAW_FEATURES_FILE, index=False)

    print(f"Processed data shape: {df_final.shape}")
    print(f"Number of PCA features: {len(feature_columns)}")


if __name__ == "__main__":
    main()
