
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/uk/unclean focus.csv")
df = pd.read_csv(file_path)

mileage = pd.to_numeric(
    df["mileage"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

mileage2 = pd.to_numeric(
    df["mileage2"].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

candidates = df[mileage.isna() & mileage2.gt(200)].copy()

columns = [
    "model", "year", "price", "transmission",
    "mileage2", "fuel type", "fuel type2",
    "engine size", "engine size2"
]

print("FOCUS CANDIDATE DUPLICATE INVESTIGATION")
print("=" * 60)

print("Candidate records:", len(candidates))
print(
    "Repeated specification groups:",
    candidates.groupby(columns, dropna=False).size().gt(1).sum()
)

repeated = (
    candidates.groupby(columns, dropna=False)
    .size()
    .reset_index(name="record_count")
)

repeated = repeated[repeated["record_count"] > 1]

print("\nRepeated specification groups:")
print(repeated.to_string(index=False))
