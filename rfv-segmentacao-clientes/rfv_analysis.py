from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "online_retail.csv"
OUTPUT_DIR = Path(__file__).parent / "outputs"
FEATURES = ["recency_days", "frequency_orders", "monetary_value"]


def load_transactions(path: Path) -> pd.DataFrame:
    """Load Online Retail transactions and apply documented quality filters."""
    df = pd.read_csv(path, encoding="ISO-8859-1")
    required = {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    df = df.dropna(subset=["CustomerID", "InvoiceDate", "InvoiceNo"])
    df = df.drop_duplicates().copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])

    # Remove cancelled invoices (prefix C) and non-positive sales lines.
    invoice = df["InvoiceNo"].astype(str).str.strip()
    df = df[~invoice.str.upper().str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()
    df["CustomerID"] = df["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["line_revenue"] = df["Quantity"] * df["UnitPrice"]
    return df


def build_rfm(transactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customer recency, order frequency, and sales value."""
    observation_date = transactions["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = transactions.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        frequency_orders=("InvoiceNo", "nunique"),
        monetary_value=("line_revenue", "sum"),
    )
    rfm["recency_days"] = (observation_date - rfm["last_purchase"].dt.normalize()).dt.days
    return rfm[FEATURES].reset_index()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    tx = load_transactions(DATA_PATH)
    rfm = build_rfm(tx)
    # Log transform reduces skew while retaining every customer; standardize for K-Means.
    model_data = rfm[FEATURES].copy()
    model_data["recency_days"] = model_data["recency_days"].clip(lower=0)
    model_data["frequency_orders"] = model_data["frequency_orders"].clip(lower=1)
    model_data["monetary_value"] = model_data["monetary_value"].clip(lower=0)
    transformed = model_data.copy()
    transformed["recency_days"] = -__import__("numpy").log1p(transformed["recency_days"])
    transformed["frequency_orders"] = __import__("numpy").log1p(transformed["frequency_orders"])
    transformed["monetary_value"] = __import__("numpy").log1p(transformed["monetary_value"])
    scaled = StandardScaler().fit_transform(transformed)

    scores = []
    models = {}
    for k in range(2, 8):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(scaled)
        scores.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(scaled, labels)})
        models[k] = (model, labels)
    score_table = pd.DataFrame(scores)
    # Choose the highest silhouette among the small candidate range; discuss limitations in README.
    best_k = int(score_table.loc[score_table["silhouette"].idxmax(), "k"])
    rfm["cluster"] = models[best_k][1]
    score_table.to_csv(OUTPUT_DIR / "model_selection.csv", index=False)
    rfm.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
    summary = rfm.groupby("cluster")[FEATURES].median().round(2)
    summary.insert(0, "customers", rfm.groupby("cluster").size())
    summary.to_csv(OUTPUT_DIR / "segment_profiles.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(score_table["k"], score_table["silhouette"], marker="o", color="#2878B5")
    ax.set(title="Silhouette score by number of clusters", xlabel="Number of clusters (k)", ylabel="Silhouette score")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "silhouette_by_k.png", dpi=160)

    print(f"Customers analyzed: {len(rfm):,}")
    print(f"Selected k: {best_k} (highest silhouette among tested values)")
    print("Median customer metrics by cluster:")
    print(summary.to_string())
    print(f"Outputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

