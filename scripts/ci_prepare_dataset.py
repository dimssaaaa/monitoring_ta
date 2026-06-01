"""Generate a minimal retail_sales_dataset.csv for CI when remote data is unavailable."""

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    n = 800

    quantity = rng.integers(1, 20, size=n)
    price = rng.integers(10, 2000, size=n)
    total = quantity * price
    threshold = float(np.median(total))

    genders = rng.choice(["Male", "Female"], size=n)
    categories = rng.choice(
        ["Beauty", "Clothing", "Electronics", "Home", "Sports"], size=n
    )
    base_date = pd.Timestamp("2023-01-01")
    dates = [base_date + pd.Timedelta(days=int(d)) for d in rng.integers(0, 365, size=n)]

    df = pd.DataFrame(
        {
            "Transaction ID": np.arange(1, n + 1),
            "Date": dates,
            "Customer ID": rng.integers(1000, 9999, size=n),
            "Gender": genders,
            "Age": rng.integers(18, 70, size=n),
            "Product Category": categories,
            "Quantity": quantity,
            "Price per Unit": price,
            "Total Amount": total,
            "High_Value": (total > threshold).astype(int),
        }
    )

    out = Path("data/retail_sales_dataset.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[INFO] Wrote CI sample dataset: {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
