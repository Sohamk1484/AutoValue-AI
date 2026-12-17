"""Consolidated, reproducible Exploratory Data Analysis (EDA) for UK processed datasets."""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed" / "uk"
QUARANTINE_DIR = ROOT / "data" / "quarantine" / "uk"
REPORT_PATH = ROOT / "docs" / "uk_eda_report.md"
FIGURES_DIR = ROOT / "docs" / "figures" / "uk_eda"

DATASET_FILES = [
    "audi.csv",
    "bmw.csv",
    "cclass.csv",
    "focus.csv",
    "ford.csv",
    "hyundi.csv",
    "merc.csv",
    "skoda.csv",
    "toyota.csv",
    "vauxhall.csv",
    "vw.csv",
]

REQUIRED_COLUMNS = [
    "model",
    "year",
    "price",
    "transmission",
    "mileage",
    "fuel_type",
    "engine_size",
    "brand",
    "market",
    "currency",
    "source_file",
]
OPTIONAL_COLUMNS = ["tax", "mpg"]
ALLOWED_COLUMNS = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS)
CORE_SPEC_COLUMNS = [
    "brand",
    "model",
    "year",
    "price",
    "transmission",
    "mileage",
    "fuel_type",
    "engine_size",
]

# Dataset collection ends in 2020; vehicle_age = 2020 - year is used strictly in memory.
COLLECTION_REFERENCE_YEAR = 2020
MAX_VALID_YEAR = 2026


def load_processed_uk_data(data_dir=PROCESSED_DIR, files=DATASET_FILES):
    """Load, schema-check, and combine all 11 processed UK CSVs without modifying data."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Processed UK data directory not found: {data_dir}")

    frames = []
    dup_masks = []
    file_summaries = []

    for filename in files:
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Expected processed dataset not found: {path}")

        df_part = pd.read_csv(path)

        missing_req = [col for col in REQUIRED_COLUMNS if col not in df_part.columns]
        if missing_req:
            raise ValueError(f"{filename} is missing required column(s): {missing_req}")

        unexpected = sorted(col for col in df_part.columns if col not in ALLOWED_COLUMNS)
        if unexpected:
            raise ValueError(f"{filename} contains unexpected column(s): {unexpected}")

        if int((pd.to_numeric(df_part["year"], errors="coerce") > MAX_VALID_YEAR).sum()) > 0:
            raise ValueError(
                f"{filename} contains unquarantined rows with year > {MAX_VALID_YEAR}"
            )

        # Preserve absent optional columns (tax, mpg) as NaN rather than zero.
        for opt_col in OPTIONAL_COLUMNS:
            if opt_col not in df_part.columns:
                df_part[opt_col] = np.nan

        ordered_cols = [*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS]
        df_part = df_part[ordered_cols]

        dup_masks.append(df_part.duplicated(keep="first"))
        file_summaries.append({
            "file": filename,
            "rows": len(df_part),
            "brand": str(df_part["brand"].iloc[0]),
            "tax_missing": int(df_part["tax"].isna().sum()),
            "mpg_missing": int(df_part["mpg"].isna().sum()),
        })
        frames.append(df_part)

    combined = pd.concat(frames, ignore_index=True)
    in_file_dup_mask = pd.concat(dup_masks, ignore_index=True)
    return combined, in_file_dup_mask, pd.DataFrame(file_summaries)


def compute_overview_metrics(df):
    """Compute schema, memory, missingness, and dynamic brand/model summaries."""
    total_rows, total_cols = df.shape
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

    schema_rows = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        schema_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_count": missing_count,
            "missing_pct": round(100.0 * missing_count / total_rows, 2),
            "unique_count": int(df[col].nunique(dropna=True)),
        })

    brand_counts = df["brand"].value_counts()
    model_counts = df["model"].value_counts()
    fuel_counts = df["fuel_type"].value_counts()
    trans_counts = df["transmission"].value_counts()

    return {
        "rows": total_rows,
        "columns": total_cols,
        "memory_mb": round(memory_mb, 2),
        "unique_brands": int(df["brand"].nunique()),
        "unique_models": int(df["model"].nunique()),
        "schema_table": pd.DataFrame(schema_rows),
        "brand_counts": brand_counts,
        "model_counts": model_counts,
        "fuel_counts": fuel_counts,
        "trans_counts": trans_counts,
    }


def summarize_series(series):
    """Compute descriptive statistics including IQR and key percentiles."""
    clean = series.dropna()
    q25 = float(clean.quantile(0.25))
    q75 = float(clean.quantile(0.75))
    return {
        "count": int(clean.shape[0]),
        "mean": float(clean.mean()),
        "median": float(clean.median()),
        "std": float(clean.std()),
        "iqr": q75 - q25,
        "min": float(clean.min()),
        "p01": float(clean.quantile(0.01)),
        "p05": float(clean.quantile(0.05)),
        "p25": q25,
        "p75": q75,
        "p95": float(clean.quantile(0.95)),
        "p99": float(clean.quantile(0.99)),
        "max": float(clean.max()),
        "skew": float(clean.skew()),
    }


def compute_price_analysis(df):
    """Compute overall, log1p, and grouped price statistics."""
    overall = summarize_series(df["price"])
    log_price = np.log1p(df["price"])
    log_summary = summarize_series(log_price)

    by_brand = (
        df.groupby("brand")["price"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
            min="min",
            max="max",
        )
        .sort_values("median", ascending=False)
    )
    by_brand["iqr"] = by_brand["q75"] - by_brand["q25"]

    by_fuel = (
        df.groupby("fuel_type")["price"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
        .sort_values("median", ascending=False)
    )
    by_fuel["iqr"] = by_fuel["q75"] - by_fuel["q25"]

    by_trans = (
        df.groupby("transmission")["price"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
        .sort_values("median", ascending=False)
    )
    by_trans["iqr"] = by_trans["q75"] - by_trans["q25"]

    return {
        "overall": overall,
        "log_summary": log_summary,
        "by_brand": by_brand,
        "by_fuel": by_fuel,
        "by_trans": by_trans,
    }


def compute_year_age_analysis(df):
    """Analyze vehicle manufacturing year and collection-relative age (2020 - year)."""
    age = COLLECTION_REFERENCE_YEAR - df["year"]
    old_records = df[df["year"] < 1995][
        ["source_file", "brand", "model", "year", "price", "mileage", "fuel_type", "engine_size"]
    ].sort_values("year")

    year_summary = (
        df.groupby("year")["price"]
        .agg(count="count", median_price="median", mean_price="mean")
        .sort_index()
    )

    return {
        "year_stats": summarize_series(df["year"]),
        "age_stats": summarize_series(age),
        "old_records": old_records,
        "year_summary": year_summary,
    }


def compute_mileage_analysis(df):
    """Analyze mileage distribution and cohort-level price differences."""
    bins = [-1, 999, 9999, 29999, 59999, 99999, 200000, float("inf")]
    labels = [
        "< 1,000",
        "1,000 - 9,999",
        "10,000 - 29,999",
        "30,000 - 59,999",
        "60,000 - 99,999",
        "100,000 - 200,000",
        "> 200,000",
    ]
    cohorts = pd.cut(df["mileage"], bins=bins, labels=labels)
    cohort_table = (
        df.assign(cohort=cohorts)
        .groupby("cohort", observed=False)["price"]
        .agg(count="count", median_price="median", mean_price="mean")
    )
    cohort_table["share_pct"] = 100.0 * cohort_table["count"] / len(df)

    return {
        "stats": summarize_series(df["mileage"]),
        "low_mileage_count": int((df["mileage"] < 1000).sum()),
        "low_mileage_2019_2020_count": int(
            ((df["mileage"] < 1000) & (df["year"] >= 2019)).sum()
        ),
        "high_mileage_count": int((df["mileage"] > 200000).sum()),
        "cohort_table": cohort_table,
    }


def compute_engine_analysis(df):
    """Analyze engine_size distribution and break down zero values by fuel type."""
    zero_mask = df["engine_size"] == 0
    zero_by_fuel = df.loc[zero_mask, "fuel_type"].value_counts()

    bins = [-0.01, 0.0, 1.0, 1.5, 2.0, 3.0, 6.0, float("inf")]
    labels = [
        "0.0L (Zero)",
        "0.1 - 1.0L",
        "1.1 - 1.5L",
        "1.6 - 2.0L",
        "2.1 - 3.0L",
        "3.1 - 6.0L",
        "> 6.0L",
    ]
    bands = pd.cut(df["engine_size"], bins=bins, labels=labels)
    band_table = (
        df.assign(engine_band=bands)
        .groupby("engine_band", observed=False)["price"]
        .agg(count="count", median_price="median", mean_price="mean")
    )

    return {
        "stats": summarize_series(df["engine_size"]),
        "zero_total": int(zero_mask.sum()),
        "zero_by_fuel": zero_by_fuel,
        "below_0_8_nonzero": int(((df["engine_size"] > 0) & (df["engine_size"] < 0.8)).sum()),
        "above_6_0": int((df["engine_size"] > 6.0).sum()),
        "band_table": band_table,
    }


def compute_tax_mpg_analysis(df):
    """Analyze tax and mpg distributions, missingness, and flagged extremes."""
    tax_missing = int(df["tax"].isna().sum())
    mpg_missing = int(df["mpg"].isna().sum())
    mpg_low = df[df["mpg"].notna() & (df["mpg"] < 10)]
    mpg_high = df[df["mpg"].notna() & (df["mpg"] > 200)]

    return {
        "tax_present": int(df["tax"].notna().sum()),
        "tax_missing": tax_missing,
        "tax_zero_count": int((df["tax"] == 0).sum()),
        "tax_stats": summarize_series(df["tax"]),
        "mpg_present": int(df["mpg"].notna().sum()),
        "mpg_missing": mpg_missing,
        "mpg_stats": summarize_series(df["mpg"]),
        "mpg_low_count": int(len(mpg_low)),
        "mpg_low_by_model": (
            mpg_low.groupby(["brand", "model", "fuel_type", "mpg"]).size().reset_index(name="count")
        ),
        "mpg_high_count": int(len(mpg_high)),
        "mpg_high_by_fuel": mpg_high["fuel_type"].value_counts(),
    }


def compute_correlations(df):
    """Compute Pearson and Spearman correlations across numeric features (excluding source_file)."""
    analysis_df = df[["price", "year", "mileage", "engine_size", "tax", "mpg"]].copy()
    analysis_df["vehicle_age"] = COLLECTION_REFERENCE_YEAR - analysis_df["year"]
    cols = ["price", "year", "vehicle_age", "mileage", "engine_size", "tax", "mpg"]
    analysis_df = analysis_df[cols]

    pearson = analysis_df.corr(method="pearson")
    spearman = analysis_df.corr(method="spearman")
    return {"pearson": pearson, "spearman": spearman}


def compute_duplicate_overlap_metrics(df, in_file_dup_mask):
    """Compute within-file, combined, and cross-file duplicate counts with explicit definitions."""
    within_13_beyond_first = int(in_file_dup_mask.sum())
    within_13_in_groups = 0
    within_core_beyond_first = 0
    within_core_in_groups = 0

    for _, group in df.groupby("source_file", sort=False):
        within_13_in_groups += int(group.duplicated(keep=False).sum())
        within_core_beyond_first += int(
            group.duplicated(subset=CORE_SPEC_COLUMNS, keep="first").sum()
        )
        within_core_in_groups += int(
            group.duplicated(subset=CORE_SPEC_COLUMNS, keep=False).sum()
        )

    combined_core_beyond_first = int(
        df.duplicated(subset=CORE_SPEC_COLUMNS, keep="first").sum()
    )
    combined_core_in_groups = int(
        df.duplicated(subset=CORE_SPEC_COLUMNS, keep=False).sum()
    )
    core_group_sizes = df.groupby(CORE_SPEC_COLUMNS).size()
    combined_core_dup_groups = int((core_group_sizes > 1).sum())

    cross_file_counts = df.groupby(CORE_SPEC_COLUMNS)["source_file"].nunique()
    cross_spec_groups = cross_file_counts[cross_file_counts > 1]
    cross_file_groups_count = int(len(cross_spec_groups))
    cross_file_total_rows = int(
        df.merge(
            cross_spec_groups.reset_index()[CORE_SPEC_COLUMNS],
            on=CORE_SPEC_COLUMNS,
            how="inner",
        ).shape[0]
    )

    def _pair_shared_specs(file_a, file_b):
        specs_a = df.loc[df["source_file"] == file_a, CORE_SPEC_COLUMNS].drop_duplicates()
        specs_b = df.loc[df["source_file"] == file_b, CORE_SPEC_COLUMNS].drop_duplicates()
        return int(specs_a.merge(specs_b, on=CORE_SPEC_COLUMNS, how="inner").shape[0])

    return {
        "within_13_beyond_first": within_13_beyond_first,
        "within_13_in_groups": within_13_in_groups,
        "within_core_beyond_first": within_core_beyond_first,
        "within_core_in_groups": within_core_in_groups,
        "combined_core_beyond_first": combined_core_beyond_first,
        "combined_core_in_groups": combined_core_in_groups,
        "combined_core_dup_groups": combined_core_dup_groups,
        "cross_file_beyond_first": combined_core_beyond_first - within_core_beyond_first,
        "cross_file_groups": cross_file_groups_count,
        "cross_file_total_rows": cross_file_total_rows,
        "ford_focus_shared": _pair_shared_specs("ford.csv", "focus.csv"),
        "merc_cclass_shared": _pair_shared_specs("merc.csv", "cclass.csv"),
    }


def compute_anomaly_sensitivity(df, in_file_dup_mask):
    """Run non-destructive sensitivity comparisons for known anomaly categories."""
    comparisons = []

    # 1. BMW 2 Series at GBP 123,456 (suspected placeholder price)
    bmw_2s_mask = (df["brand"] == "BMW") & (df["model"] == "2 Series")
    bmw_dummy_mask = bmw_2s_mask & (df["price"] == 123456)
    bmw_2s_all = df.loc[bmw_2s_mask, "price"]
    bmw_2s_clean = df.loc[bmw_2s_mask & ~bmw_dummy_mask, "price"]
    comparisons.append({
        "anomaly": "BMW 2 Series at GBP 123,456",
        "status": "Suspected placeholder/entry error (cause unverified)",
        "scope": "BMW 2 Series price",
        "count": int(bmw_dummy_mask.sum()),
        "before": f"mean {_fmt_gbp(bmw_2s_all.mean())}, max {_fmt_gbp(bmw_2s_all.max())}, std {_fmt_gbp(bmw_2s_all.std())}",
        "after": f"mean {_fmt_gbp(bmw_2s_clean.mean())}, max {_fmt_gbp(bmw_2s_clean.max())}, std {_fmt_gbp(bmw_2s_clean.std())}",
    })

    # 2. 17 suspicious Mercedes A-Class 4.0L listings >= GBP 100,000
    merc_ac_mask = (df["brand"] == "Mercedes-Benz") & (df["model"] == "A Class")
    merc_ac_4l_100k = merc_ac_mask & (df["engine_size"] == 4.0) & (df["price"] >= 100000)
    ac_all = df.loc[merc_ac_mask, "price"]
    ac_clean = df.loc[merc_ac_mask & ~merc_ac_4l_100k, "price"]
    comparisons.append({
        "anomaly": "17 Mercedes A-Class 4.0L >= GBP 100k",
        "status": "Suspected model misclassification (unverified)",
        "scope": "Mercedes-Benz A Class price",
        "count": int(merc_ac_4l_100k.sum()),
        "before": f"mean {_fmt_gbp(ac_all.mean())}, max {_fmt_gbp(ac_all.max())}, std {_fmt_gbp(ac_all.std())}",
        "after": f"mean {_fmt_gbp(ac_clean.mean())}, max {_fmt_gbp(ac_clean.max())}, std {_fmt_gbp(ac_clean.std())}",
    })

    # 3. Two 1970 records
    yr_1970_mask = df["year"] == 1970
    yr_all = df["year"]
    yr_clean = df.loc[~yr_1970_mask, "year"]
    comparisons.append({
        "anomaly": "Two 1970 records (M Class, Zafira)",
        "status": "Implausible model-year records (predate 1997/1999 launches; cause unverified)",
        "scope": "Dataset year / vehicle_age",
        "count": int(yr_1970_mask.sum()),
        "before": f"min year {int(yr_all.min())}, max age {COLLECTION_REFERENCE_YEAR - int(yr_all.min())}",
        "after": f"min year {int(yr_clean.min())}, max age {COLLECTION_REFERENCE_YEAR - int(yr_clean.min())}",
    })

    # 4. 245 Petrol/Diesel zero engine-size records
    pd_mask = df["fuel_type"].isin(["Petrol", "Diesel"])
    pd_zero_mask = pd_mask & (df["engine_size"] == 0)
    pd_all = df.loc[pd_mask, "engine_size"]
    pd_clean = df.loc[pd_mask & ~pd_zero_mask, "engine_size"]
    comparisons.append({
        "anomaly": "Petrol/Diesel engine_size == 0.0",
        "status": "Non-physical displacement (likely missing or unrecorded)",
        "scope": "Petrol & Diesel engine_size",
        "count": int(pd_zero_mask.sum()),
        "before": f"min {pd_all.min():.1f}L, mean {pd_all.mean():.3f}L, std {pd_all.std():.3f}L",
        "after": f"min {pd_clean.min():.1f}L, mean {pd_clean.mean():.3f}L, std {pd_clean.std():.3f}L",
    })

    # 5. 34 unusually low-MPG records (< 10)
    low_mpg_mask = df["mpg"].notna() & (df["mpg"] < 10)
    mpg_all = df["mpg"].dropna()
    mpg_no_low = df.loc[df["mpg"].notna() & ~low_mpg_mask, "mpg"]
    corr_all = df[["price", "mpg"]].dropna().corr().loc["price", "mpg"]
    corr_no_low = df.loc[~low_mpg_mask, ["price", "mpg"]].dropna().corr().loc["price", "mpg"]
    comparisons.append({
        "anomaly": "34 records with mpg < 10",
        "status": "Suspected unit or scraping anomalies (cause unverified)",
        "scope": "MPG distribution & price corr",
        "count": int(low_mpg_mask.sum()),
        "before": f"min {mpg_all.min():.1f}, mean {mpg_all.mean():.2f}, r(price,mpg)={corr_all:.3f}",
        "after": f"min {mpg_no_low.min():.1f}, mean {mpg_no_low.mean():.2f}, r(price,mpg)={corr_no_low:.3f}",
    })

    # 6. 2,273 exact in-file duplicate rows (beyond first occurrence)
    price_all = df["price"]
    price_dedup = df.loc[~in_file_dup_mask, "price"]
    focus_before = int((df["source_file"] == "focus.csv").sum())
    focus_after = int(((df["source_file"] == "focus.csv") & ~in_file_dup_mask).sum())
    comparisons.append({
        "anomaly": "2,273 exact in-file duplicates",
        "status": "Uncertain (beyond first occurrence; no VIN; matching specs do not prove same vehicle)",
        "scope": "Overall price & focus.csv count",
        "count": int(in_file_dup_mask.sum()),
        "before": f"mean {_fmt_gbp(price_all.mean())}, median {_fmt_gbp(price_all.median())}, focus n={focus_before:,}",
        "after": f"mean {_fmt_gbp(price_dedup.mean())}, median {_fmt_gbp(price_dedup.median())}, focus n={focus_after:,}",
    })

    return pd.DataFrame(comparisons)


def _save_fig(fig, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filename


def generate_charts(df, overview, price_info, year_info, mileage_info, engine_info, tax_mpg_info, corr_info, anomaly_df):
    """Create all static PNG visualizations for the UK EDA report."""
    sns.set_theme(style="whitegrid", context="notebook")
    generated = []

    # 1. Brand & top-20 model distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    brand_counts = overview["brand_counts"].sort_values()
    axes[0].barh(brand_counts.index, brand_counts.values, color="#2563eb")
    axes[0].set_title(f"UK Records by Brand ({overview['unique_brands']} Unique Brands)")
    axes[0].set_xlabel("Record Count")
    for idx, val in enumerate(brand_counts.values):
        axes[0].text(val + 200, idx, f"{val:,}", va="center", fontsize=8)
    axes[0].set_xlim(0, brand_counts.max() * 1.15)

    top_models = overview["model_counts"].head(20).sort_values()
    axes[1].barh(top_models.index, top_models.values, color="#0d9488")
    axes[1].set_title(f"Top 20 Models (of {overview['unique_models']} Unique Models)")
    axes[1].set_xlabel("Record Count")
    for idx, val in enumerate(top_models.values):
        axes[1].text(val + 100, idx, f"{val:,}", va="center", fontsize=8)
    axes[1].set_xlim(0, top_models.max() * 1.15)
    fig.tight_layout()
    generated.append(_save_fig(fig, "01_brand_and_model_distribution.png"))

    # 2. Price distribution (raw & log1p)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(df["price"], bins=60, color="#2563eb", edgecolor="white")
    axes[0].axvline(price_info["overall"]["mean"], color="#dc2626", linestyle="--", label=f"Mean: £{price_info['overall']['mean']:,.0f}")
    axes[0].axvline(price_info["overall"]["median"], color="#16a34a", linestyle="-", label=f"Median: £{price_info['overall']['median']:,.0f}")
    axes[0].set_title("Overall Price Distribution (GBP)")
    axes[0].set_xlabel("Price (GBP £)")
    axes[0].set_ylabel("Number of Vehicles")
    axes[0].legend()

    log_p = np.log1p(df["price"])
    axes[1].hist(log_p, bins=60, color="#7c3aed", edgecolor="white")
    axes[1].axvline(log_p.mean(), color="#dc2626", linestyle="--", label=f"Mean: {log_p.mean():.2f}")
    axes[1].axvline(log_p.median(), color="#16a34a", linestyle="-", label=f"Median: {log_p.median():.2f}")
    axes[1].set_title("Log-Transformed Price Distribution: log1p(price)")
    axes[1].set_xlabel("log1p(Price in GBP)")
    axes[1].set_ylabel("Number of Vehicles")
    axes[1].legend()
    fig.tight_layout()
    generated.append(_save_fig(fig, "02_price_distribution.png"))

    # 3. Price comparisons by brand and fuel type
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    brand_order = price_info["by_brand"].index.tolist()
    sns.boxplot(data=df, y="brand", x="price", order=brand_order, ax=axes[0], color="#60a5fa", fliersize=2)
    axes[0].set_xscale("log")
    axes[0].set_title("Price Distribution by Brand (Log Scale)")
    axes[0].set_xlabel("Price (GBP £, log scale)")
    axes[0].set_ylabel("Brand")

    fuel_order = price_info["by_fuel"].index.tolist()
    sns.boxplot(data=df, x="fuel_type", y="price", order=fuel_order, ax=axes[1], color="#34d399", fliersize=2)
    axes[1].set_yscale("log")
    axes[1].set_title("Price Distribution by Fuel Type (Log Scale)")
    axes[1].set_xlabel("Fuel Type")
    axes[1].set_ylabel("Price (GBP £, log scale)")
    fig.tight_layout()
    generated.append(_save_fig(fig, "03_price_by_brand_and_fuel.png"))

    # 4. Vehicle year distribution & price vs year depreciation
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    yr_counts = df["year"].value_counts().sort_index()
    axes[0].bar(yr_counts.index.astype(str), yr_counts.values, color="#2563eb")
    axes[0].set_title("Vehicle Manufacturing Year Distribution (1970–2020)")
    axes[0].set_xlabel("Year (2020 = collection reference)")
    axes[0].set_ylabel("Record Count")
    axes[0].tick_params(axis="x", rotation=60, labelsize=8)
    axes[0].annotate("2 records at 1970,\n1 record at 1991", xy=(0, yr_counts.iloc[0]), xytext=(2, yr_counts.max() * 0.65),
                     arrowprops=dict(arrowstyle="->", color="#dc2626"), fontsize=8, color="#dc2626")

    recent = df[df["year"] >= 2005]
    top_5_brands = overview["brand_counts"].head(5).index.tolist()
    trend = (
        recent[recent["brand"].isin(top_5_brands)]
        .groupby(["year", "brand"])["price"]
        .agg(["count", "median"])
        .reset_index()
    )
    trend = trend[trend["count"] >= 10]
    sns.lineplot(data=trend, x="year", y="median", hue="brand", marker="o", ax=axes[1])
    axes[1].set_title("Median Price vs. Year (Top 5 Brands, n >= 10)")
    axes[1].set_xlabel("Manufacturing Year")
    axes[1].set_ylabel("Median Price (GBP £)")
    fig.tight_layout()
    generated.append(_save_fig(fig, "04_year_and_age_depreciation.png"))

    # 5. Mileage distribution & price vs mileage
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["mileage"], bins=60, color="#0284c7", edgecolor="white")
    axes[0].axvline(1000, color="#dc2626", linestyle="--", label=f"< 1,000 mi ({mileage_info['low_mileage_count']:,} rows)")
    axes[0].axvline(200000, color="#9333ea", linestyle=":", label=f"> 200,000 mi ({mileage_info['high_mileage_count']} rows)")
    axes[0].set_title("Mileage Distribution (Miles)")
    axes[0].set_xlabel("Mileage (Miles)")
    axes[0].set_ylabel("Number of Vehicles")
    axes[0].legend()

    main_mi = df[df["mileage"] <= 200000]
    hb = axes[1].hexbin(main_mi["mileage"], main_mi["price"], gridsize=45, bins="log", cmap="YlGnBu", mincnt=1)
    fig.colorbar(hb, ax=axes[1], label="log10(Record Count)")
    axes[1].set_title("Price vs. Mileage (0 - 200,000 Miles)")
    axes[1].set_xlabel("Mileage (Miles)")
    axes[1].set_ylabel("Price (GBP £)")
    fig.tight_layout()
    generated.append(_save_fig(fig, "05_mileage_distribution_and_price.png"))

    # 6. Engine size distribution & price vs engine size
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    eng_counts = df["engine_size"].value_counts().sort_index()
    top_eng = eng_counts[eng_counts >= 20]
    axes[0].bar(top_eng.index.astype(str), top_eng.values, color="#ea580c")
    axes[0].set_title("Engine Size Distribution (Displacements with n >= 20)")
    axes[0].set_xlabel("Engine Size (Litres)")
    axes[0].set_ylabel("Number of Vehicles")
    axes[0].tick_params(axis="x", rotation=60, labelsize=8)

    band_tbl = engine_info["band_table"].reset_index()
    axes[1].bar(band_tbl["engine_band"].astype(str), band_tbl["median_price"], color="#d97706")
    axes[1].set_title("Median Price by Engine Size Band")
    axes[1].set_xlabel("Engine Size Band (Litres)")
    axes[1].set_ylabel("Median Price (GBP £)")
    axes[1].tick_params(axis="x", rotation=25, labelsize=8)
    for idx, row in band_tbl.iterrows():
        axes[1].text(idx, row["median_price"] + 500, f"n={int(row['count']):,}", ha="center", fontsize=7)
    fig.tight_layout()
    generated.append(_save_fig(fig, "06_engine_size_and_price.png"))

    # 7. Fuel type & transmission distributions and price comparisons
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fuel_c = overview["fuel_counts"].sort_values()
    axes[0, 0].barh(fuel_c.index, fuel_c.values, color="#0d9488")
    axes[0, 0].set_title("Vehicle Count by Fuel Type")
    axes[0, 0].set_xlabel("Record Count")

    trans_c = overview["trans_counts"].sort_values()
    axes[0, 1].barh(trans_c.index, trans_c.values, color="#4f46e5")
    axes[0, 1].set_title("Vehicle Count by Transmission")
    axes[0, 1].set_xlabel("Record Count")

    sns.boxplot(data=df, x="transmission", y="price", order=price_info["by_trans"].index, ax=axes[1, 0], color="#818cf8", fliersize=2)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Price by Transmission (Log Scale)")
    axes[1, 0].set_xlabel("Transmission")
    axes[1, 0].set_ylabel("Price (GBP £, log scale)")

    fuel_med = price_info["by_fuel"]["median"].sort_values()
    axes[1, 1].barh(fuel_med.index, fuel_med.values, color="#14b8a6")
    axes[1, 1].set_title("Median Price by Fuel Type")
    axes[1, 1].set_xlabel("Median Price (GBP £)")
    fig.tight_layout()
    generated.append(_save_fig(fig, "07_fuel_and_transmission_analysis.png"))

    # 8. Brand-by-fuel-type cross-tabulation heatmap
    ct_pct = pd.crosstab(df["brand"], df["fuel_type"], normalize="index") * 100.0
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(ct_pct, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "Share of Brand (%)"}, ax=ax)
    ax.set_title("Brand-by-Fuel-Type Composition (% Within Brand)")
    ax.set_xlabel("Fuel Type")
    ax.set_ylabel("Brand")
    fig.tight_layout()
    generated.append(_save_fig(fig, "08_brand_by_fuel_crosstab.png"))

    # 9. Tax and MPG distributions and relationships with price
    valid_tm = df.dropna(subset=["tax", "mpg"])
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes[0, 0].hist(valid_tm["tax"], bins=30, color="#2563eb", edgecolor="white")
    axes[0, 0].set_title(f"Road Tax Distribution (n = {len(valid_tm):,}; missing = {tax_mpg_info['tax_missing']:,})")
    axes[0, 0].set_xlabel("Annual Road Tax (GBP £)")
    axes[0, 0].set_ylabel("Number of Vehicles")

    main_mpg = valid_tm[(valid_tm["mpg"] >= 10) & (valid_tm["mpg"] <= 120)]
    axes[0, 1].hist(main_mpg["mpg"], bins=40, color="#059669", edgecolor="white")
    axes[0, 1].set_title(f"MPG Distribution (10-120 MPG; <10: {tax_mpg_info['mpg_low_count']}, >200: {tax_mpg_info['mpg_high_count']})")
    axes[0, 1].set_xlabel("Fuel Economy (MPG)")
    axes[0, 1].set_ylabel("Number of Vehicles")

    tax_bins = pd.cut(valid_tm["tax"], bins=[-1, 0, 100, 150, 200, 300, 600], labels=["£0", "£1-100", "£101-150", "£151-200", "£201-300", ">£300"])
    tax_med = valid_tm.assign(tax_band=tax_bins).groupby("tax_band", observed=False)["price"].median()
    axes[1, 0].bar(tax_med.index.astype(str), tax_med.values, color="#3b82f6")
    axes[1, 0].set_title("Median Price by Road Tax Band")
    axes[1, 0].set_xlabel("Road Tax Band (GBP £)")
    axes[1, 0].set_ylabel("Median Price (GBP £)")

    hb2 = axes[1, 1].hexbin(main_mpg["mpg"], main_mpg["price"], gridsize=40, bins="log", cmap="Greens", mincnt=1)
    fig.colorbar(hb2, ax=axes[1, 1], label="log10(Record Count)")
    axes[1, 1].set_title("Price vs. MPG (10 - 120 MPG Main Band)")
    axes[1, 1].set_xlabel("Fuel Economy (MPG)")
    axes[1, 1].set_ylabel("Price (GBP £)")
    fig.tight_layout()
    generated.append(_save_fig(fig, "09_tax_and_mpg_analysis.png"))

    # 10. Pearson & Spearman correlation heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(corr_info["pearson"], annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
    axes[0].set_title("Pearson Correlation (Linear Associations)")
    sns.heatmap(corr_info["spearman"], annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
    axes[1].set_title("Spearman Correlation (Monotonic Rank Associations)")
    fig.tight_layout()
    generated.append(_save_fig(fig, "10_correlation_heatmaps.png"))

    # 11. Known anomaly summary counts chart
    fig, ax = plt.subplots(figsize=(10, 5))
    ordered_anom = anomaly_df.sort_values("count")
    ax.barh(ordered_anom["anomaly"], ordered_anom["count"], color="#e11d48")
    ax.set_xscale("log")
    ax.set_title("Known Anomaly & Duplicate Diagnostic Counts (Log Scale)")
    ax.set_xlabel("Affected Record Count (log scale)")
    for idx, val in enumerate(ordered_anom["count"]):
        ax.text(val * 1.15, idx, f"{val:,}", va="center", fontsize=8)
    ax.set_xlim(0.8, ordered_anom["count"].max() * 3.0)
    fig.tight_layout()
    generated.append(_save_fig(fig, "11_anomaly_sensitivity.png"))

    return generated


def _fmt_gbp(value):
    """Format GBP summary statistics consistently without dropping fractional precision."""
    if abs(value - round(value)) > 1e-6:
        return f"£{value:,.2f}"
    return f"£{value:,.0f}"


def _fmt_num(value):
    """Format numeric summary statistics preserving fractional halves when present."""
    if abs(value - round(value)) > 1e-6:
        return f"{value:,.1f}" if abs(value * 10 - round(value * 10)) < 1e-6 else f"{value:,.2f}"
    return f"{value:,.0f}"


def _df_to_markdown(frame):
    """Render a small DataFrame to a GitHub-Flavored Markdown table without extra dependencies."""
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def build_eda_report(file_summaries, overview, price_info, year_info, mileage_info, engine_info, tax_mpg_info, corr_info, anomaly_df, dup_overlap, charts):
    """Generate the comprehensive Markdown UK EDA report referencing generated PNGs."""
    p_all = price_info["overall"]
    p_log = price_info["log_summary"]
    m_stats = mileage_info["stats"]
    e_stats = engine_info["stats"]
    y_stats = year_info["year_stats"]
    a_stats = year_info["age_stats"]

    schema_md = _df_to_markdown(overview["schema_table"])

    brand_tbl = price_info["by_brand"].reset_index()
    brand_tbl["share_pct"] = (100.0 * brand_tbl["count"] / overview["rows"]).map(lambda x: f"{x:.2f}%")
    for col in ("mean", "median", "std", "iqr", "min", "max"):
        brand_tbl[col] = brand_tbl[col].map(_fmt_gbp)
    brand_tbl = brand_tbl[["brand", "count", "share_pct", "median", "mean", "iqr", "min", "max"]]
    brand_md = _df_to_markdown(brand_tbl)

    fuel_tbl = price_info["by_fuel"].reset_index()
    fuel_tbl["share_pct"] = (100.0 * fuel_tbl["count"] / overview["rows"]).map(lambda x: f"{x:.2f}%")
    for col in ("mean", "median", "std", "iqr"):
        fuel_tbl[col] = fuel_tbl[col].map(_fmt_gbp)
    fuel_tbl = fuel_tbl[["fuel_type", "count", "share_pct", "median", "mean", "iqr"]]
    fuel_md = _df_to_markdown(fuel_tbl)

    trans_tbl = price_info["by_trans"].reset_index()
    trans_tbl["share_pct"] = (100.0 * trans_tbl["count"] / overview["rows"]).map(lambda x: f"{x:.2f}%")
    for col in ("mean", "median", "std", "iqr"):
        trans_tbl[col] = trans_tbl[col].map(_fmt_gbp)
    trans_tbl = trans_tbl[["transmission", "count", "share_pct", "median", "mean", "iqr"]]
    trans_md = _df_to_markdown(trans_tbl)

    mileage_tbl = mileage_info["cohort_table"].reset_index()
    mileage_tbl["share_pct"] = mileage_tbl["share_pct"].map(lambda x: f"{x:.2f}%")
    mileage_tbl["median_price"] = mileage_tbl["median_price"].map(_fmt_gbp)
    mileage_tbl["mean_price"] = mileage_tbl["mean_price"].map(_fmt_gbp)
    mileage_md = _df_to_markdown(mileage_tbl)

    old_rec_tbl = year_info["old_records"].copy()
    old_rec_tbl["price"] = old_rec_tbl["price"].map(_fmt_gbp)
    old_rec_md = _df_to_markdown(old_rec_tbl)

    zero_fuel_tbl = engine_info["zero_by_fuel"].reset_index()
    zero_fuel_tbl.columns = ["fuel_type", "zero_engine_count"]
    zero_fuel_md = _df_to_markdown(zero_fuel_tbl)

    pearson_tbl = corr_info["pearson"].round(3).reset_index().rename(columns={"index": "feature"})
    spearman_tbl = corr_info["spearman"].round(3).reset_index().rename(columns={"index": "feature"})

    anomaly_md = _df_to_markdown(anomaly_df)

    dup_overlap_tbl = pd.DataFrame([
        {
            "scope": "Within-file exact rows (13 columns)",
            "duplicated_beyond_first": f"{dup_overlap['within_13_beyond_first']:,}",
            "total_rows_in_dup_groups": f"{dup_overlap['within_13_in_groups']:,}",
            "distinct_dup_groups": "Computed per file",
            "interpretation": "Identical processed rows inside individual source CSVs (`focus.csv`: 696 of 2,273).",
        },
        {
            "scope": "Within-file core-8 vehicle specs",
            "duplicated_beyond_first": f"{dup_overlap['within_core_beyond_first']:,}",
            "total_rows_in_dup_groups": f"{dup_overlap['within_core_in_groups']:,}",
            "distinct_dup_groups": "Computed per file",
            "interpretation": "Identical `brand, model, year, price, transmission, mileage, fuel_type, engine_size` inside individual files.",
        },
        {
            "scope": "Combined core-8 vehicle specs (all 11 files)",
            "duplicated_beyond_first": f"{dup_overlap['combined_core_beyond_first']:,}",
            "total_rows_in_dup_groups": f"{dup_overlap['combined_core_in_groups']:,}",
            "distinct_dup_groups": f"{dup_overlap['combined_core_dup_groups']:,}",
            "interpretation": "Combined repeated core-8 specs across the 108,539-row dataset, ignoring `source_file`, `tax`, and `mpg`.",
        },
        {
            "scope": "Cross-file core-8 matches (`combined - within`)",
            "duplicated_beyond_first": f"{dup_overlap['cross_file_beyond_first']:,}",
            "total_rows_in_dup_groups": f"{dup_overlap['cross_file_total_rows']:,}",
            "distinct_dup_groups": f"{dup_overlap['cross_file_groups']:,}",
            "interpretation": (
                f"Concentrated in `ford.csv`/`focus.csv` ({dup_overlap['ford_focus_shared']:,} shared specs) "
                f"and `merc.csv`/`cclass.csv` ({dup_overlap['merc_cclass_shared']:,} shared specs); 0 across other 7 brands."
            ),
        },
    ])
    dup_overlap_md = _df_to_markdown(dup_overlap_tbl)

    lines = [
        "# UK Used-Car Exploratory Data Analysis (EDA) Report",
        "",
        "Automated exploratory analysis of the **108,539 ML-ready UK records** across **11 processed datasets** (`data/processed/uk/`). The quarantined `ford.csv` future-year (`2060`) record in `data/quarantine/uk/` is excluded from this primary analysis.",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Dataset scale:** `{overview['rows']:,}` records across `{overview['columns']}` canonical columns (`{overview['unique_brands']}` unique car brands, `{overview['unique_models']}` unique model labels, `{overview['memory_mb']:.2f}` MB in memory).",
        f"- **Target (`price`):** Right-skewed (`skewness = {p_all['skew']:.2f}`); median price is **{_fmt_gbp(p_all['median'])}** (IQR {_fmt_gbp(p_all['iqr'])}), mean is **{_fmt_gbp(p_all['mean'])}** (std {_fmt_gbp(p_all['std'])}), ranging from {_fmt_gbp(p_all['min'])} to {_fmt_gbp(p_all['max'])}. Applying `log1p(price)` reduces skewness to `{p_log['skew']:.2f}`.",
        f"- **Strongest observed associations:** Newer `year` (`r = {corr_info['pearson'].loc['price', 'year']:.3f}`, `rho = {corr_info['spearman'].loc['price', 'year']:.3f}`), larger `engine_size` (`r = {corr_info['pearson'].loc['price', 'engine_size']:.3f}`), and lower `mileage` (`r = {corr_info['pearson'].loc['price', 'mileage']:.3f}`, `rho = {corr_info['spearman'].loc['price', 'mileage']:.3f}`) correlate strongly with higher price.",
        f"- **Structural missingness:** `tax` and `mpg` are missing in `{tax_mpg_info['tax_missing']:,}` rows (`{100.0 * tax_mpg_info['tax_missing'] / overview['rows']:.2f}%`), corresponding strictly to `cclass.csv` (`3,899`) and `focus.csv` (`5,454`). Missing optional values are preserved as `NaN`, not zero.",
        "- **Observed anomalies vs. suspected causes:** None were deleted silently. Observed non-physical/implausible values (`245` Petrol/Diesel `0.0L` engines, two `1970` records predating `M Class`/`Zafira` launch years) and suspected source issues (`BMW 2 Series` at `£123,456`, `17` Mercedes `A Class` `4.0L >= £100k` listings, `34` `< 10` MPG rows, `2,273` exact within-file duplicates) are documented separately without claiming unverified root causes.",
        "",
        "## 2. Dataset Overview & Schema",
        "",
        schema_md,
        "",
        f"Note: `source_file` tracks CSV provenance only (`11` values) and must **not** be used as a predictive feature.",
        "",
        "![Brand and Top Model Distribution](figures/uk_eda/01_brand_and_model_distribution.png)",
        "",
        "## 3. Price Analysis (Overall, Log-Transformed, Brand & Fuel)",
        "",
        f"- **Percentiles (GBP):** `p1` {_fmt_gbp(p_all['p01'])}, `p5` {_fmt_gbp(p_all['p05'])}, `p25` {_fmt_gbp(p_all['p25'])}, `p50` {_fmt_gbp(p_all['median'])}, `p75` {_fmt_gbp(p_all['p75'])}, `p95` {_fmt_gbp(p_all['p95'])}, `p99` {_fmt_gbp(p_all['p99'])}.",
        f"- **`log1p(price)` summary:** mean `{p_log['mean']:.3f}`, median `{p_log['median']:.3f}`, std `{p_log['std']:.3f}`, skewness `{p_log['skew']:.3f}`.",
        "",
        "![Overall and Log1p Price Distribution](figures/uk_eda/02_price_distribution.png)",
        "",
        "### Price by Brand",
        "",
        brand_md,
        "",
        "![Price by Brand and Fuel Type](figures/uk_eda/03_price_by_brand_and_fuel.png)",
        "",
        "## 4. Vehicle Year & Collection-Reference Age",
        "",
        f"- **Collection reference note:** In-memory `vehicle_age` is calculated as `2020 - year` because the UK source collection runs through `2020` (not the present calendar year `2026`).",
        "- **Collinearity warning:** `year` and `vehicle_age` are exact linear inverses (`r = -1.0`, `rho = -1.0`). A model must **not** use both simultaneously: if `vehicle_age` is selected, exclude `year`, and vice versa.",
        f"- **Year & age range:** `year` spans `{int(y_stats['min'])}` to `{int(y_stats['max'])}` (median `{int(y_stats['median'])}`, IQR `{y_stats['iqr']:.0f}`); `vehicle_age` spans `{int(a_stats['min'])}` to `{int(a_stats['max'])}` years (median `{int(a_stats['median'])}`).",
        "- **Pre-1995 records preserved for inspection (note: `1970` predates `M Class` 1997 and `Zafira` 1999 model launches; root cause is unverified):**",
        "",
        old_rec_md,
        "",
        "![Year Distribution and Price Depreciation](figures/uk_eda/04_year_and_age_depreciation.png)",
        "",
        "## 5. Mileage Analysis",
        "",
        f"- **Summary:** mean `{m_stats['mean']:,.2f}` miles, median `{_fmt_num(m_stats['median'])}` miles (IQR `{_fmt_num(m_stats['iqr'])}`), min `{m_stats['min']:,.0f}`, max `{m_stats['max']:,.0f}`.",
        f"- **Low-mileage cohort (`< 1,000` mi):** `{mileage_info['low_mileage_count']:,}` records, of which `{mileage_info['low_mileage_2019_2020_count']:,}` (`{100.0 * mileage_info['low_mileage_2019_2020_count'] / mileage_info['low_mileage_count']:.1f}%`) are `2019–2020` nearly-new/pre-registered vehicles.",
        f"- **High-mileage tail (`> 200,000` mi):** `{mileage_info['high_mileage_count']}` Diesel vehicles (`212,000–323,000` miles).",
        "",
        mileage_md,
        "",
        "![Mileage Distribution and Price vs Mileage](figures/uk_eda/05_mileage_distribution_and_price.png)",
        "",
        "## 6. Engine Size & Zero Engine-Size Breakdown",
        "",
        f"- **Summary:** mean `{e_stats['mean']:.2f}L`, median `{e_stats['median']:.1f}L` (IQR `{e_stats['iqr']:.1f}L`), min `{e_stats['min']:.1f}L`, max `{e_stats['max']:.1f}L`.",
        f"- **Small & large non-zero extremes:** `{engine_info['below_0_8_nonzero']}` records at `0.6L` (BMW `i3` range-extender) and `{engine_info['above_6_0']}` records `> 6.0L` (`6.2L` AMG Mercedes, `6.3L` Audi `A8`, `6.6L` BMW `7 Series`).",
        f"- **Zero engine-size records (`{engine_info['zero_total']}` total):**",
        "",
        zero_fuel_md,
        "",
        "![Engine Size Distribution and Median Price](figures/uk_eda/06_engine_size_and_price.png)",
        "",
        "## 7. Fuel Type, Transmission & Brand Mix",
        "",
        "### Price by Fuel Type",
        "",
        fuel_md,
        "",
        "### Price by Transmission",
        "",
        trans_md,
        "",
        "![Fuel and Transmission Analysis](figures/uk_eda/07_fuel_and_transmission_analysis.png)",
        "",
        "![Brand by Fuel Type Cross-Tabulation](figures/uk_eda/08_brand_by_fuel_crosstab.png)",
        "",
        "## 8. Road Tax & MPG (Including Missingness)",
        "",
        f"- **Present vs. missing:** `{tax_mpg_info['tax_present']:,}` rows have `tax` and `mpg`; `{tax_mpg_info['tax_missing']:,}` rows (`cclass.csv` and `focus.csv`) are `NaN`.",
        f"- **Road tax (`tax`):** median `{_fmt_gbp(tax_mpg_info['tax_stats']['median'])}` (IQR `{_fmt_gbp(tax_mpg_info['tax_stats']['iqr'])}`), max `{_fmt_gbp(tax_mpg_info['tax_stats']['max'])}`; `{tax_mpg_info['tax_zero_count']:,}` vehicles are in the £0 VED band.",
        f"- **Fuel economy (`mpg`):** median `{tax_mpg_info['mpg_stats']['median']:.1f}` MPG (IQR `{tax_mpg_info['mpg_stats']['iqr']:.1f}`), min `{tax_mpg_info['mpg_stats']['min']:.1f}`, max `{tax_mpg_info['mpg_stats']['max']:.1f}`.",
        f"- **Flagged MPG groups preserved:** `{tax_mpg_info['mpg_low_count']}` records with `mpg < 10` (suspected unit or scraping anomalies such as `0.3`, `1.1`, `2.8`, `5.5`, `6.0`, `8.8`; cause unverified) and `{tax_mpg_info['mpg_high_count']}` records with `mpg > 200` (Hybrid/Electric WLTP ratings).",
        "",
        "![Road Tax and MPG Analysis](figures/uk_eda/09_tax_and_mpg_analysis.png)",
        "",
        "## 9. Correlations & Feature Relationships",
        "",
        "Correlations below measure linear (`Pearson`) and monotonic (`Spearman`) associations only—**correlation does not establish causation** (for example, newer cars carry lower `mileage` and different `tax` rules simultaneously). Note that `year` and `vehicle_age` show `-1.0` correlation because one is a direct linear inverse of the other; only one should be passed to ML models.",
        "",
        "### Pearson Correlation",
        "",
        _df_to_markdown(pearson_tbl),
        "",
        "### Spearman Correlation",
        "",
        _df_to_markdown(spearman_tbl),
        "",
        "![Pearson and Spearman Correlation Heatmaps](figures/uk_eda/10_correlation_heatmaps.png)",
        "",
        "## 10. Known Anomaly Sensitivity & Duplicate Overlap Analysis",
        "",
        "All diagnostic comparisons below are **non-destructive** (no records were removed):",
        "",
        anomaly_md,
        "",
        "![Known Anomaly Diagnostic Counts](figures/uk_eda/11_anomaly_sensitivity.png)",
        "",
        "### Duplicate & Cross-File Specification Overlap",
        "",
        "Because these datasets lack a unique vehicle identifier (VIN or registration), **matching specifications do not prove that two records represent the same physical vehicle**. Below, `duplicated_beyond_first` counts excess rows after retaining the first occurrence (`keep='first'`), `total_rows_in_dup_groups` counts every row participating in a repeated group (`keep=False`), and `distinct_dup_groups` counts unique repeated specification keys:",
        "",
        dup_overlap_md,
        "",
        "## 11. Implications, Recommendations & Limitations",
        "",
        "### Feature-Engineering Implications",
        "- Compute `vehicle_age` relative to `2020` (`2020 - year`) rather than `2026` until mixed-era data is introduced, and **exclude `year` if `vehicle_age` is included** (or exclude `vehicle_age` if `year` is used) because they are perfectly inversely collinear (`r = -1.0`).",
        "- Consider `log1p(price)` target transformation (or RMSLE/MAE-aware objectives) because `price` has skewness `" + f"{p_all['skew']:.2f}" + "` vs. `" + f"{p_log['skew']:.2f}" + "` after `log1p`.",
        "- Encode high-cardinality `model` (`" + f"{overview['unique_models']}" + "` labels) with frequency/target-encoding inside CV folds or tree-friendly encoders; never pass `source_file` as a feature.",
        "- Keep `tax` and `mpg` missingness as `NaN` with explicit missingness flags (rather than `0`, which falsely mimics £0 VED tax).",
        "- Add an explicit indicator or imputation experiment for the `245` Petrol/Diesel `engine_size == 0.0` records distinct from Electric/Hybrid.",
        "",
        "### Preliminary Modelling & Splitting Recommendations",
        "- Tree-based ensembles (LightGBM/XGBoost/RandomForest/HistGradientBoosting) naturally capture non-linear depreciation, interaction terms (`brand × model × engine_size × year`), and native `NaN` handling for `tax`/`mpg`.",
        f"- **Leakage-aware evaluation (do not split randomly alone):** With `{dup_overlap['combined_core_beyond_first']:,}` combined core-8 duplicate rows beyond first occurrence (`{dup_overlap['cross_file_beyond_first']:,}` across `ford/focus` and `merc/cclass`), random train/test splitting risks specification leakage across train and test (and `tax`/`mpg` `NaN` patterns could proxy `focus.csv`/`cclass.csv`). Evaluate **group-aware splits** grouped by the 8-column core vehicle-specification key (`brand, model, year, price, transmission, mileage, fuel_type, engine_size`) so all rows sharing an identical specification stay together in either train or validation/test, alongside standard stratified/random baselines for comparison.",
        "- Run controlled ablation experiments comparing full data vs. excluding observed implausible or suspected anomalous rows (`BMW 2 Series £123,456`, two `1970` rows, `17` `4.0L` `A Class >= £100k`, `mpg < 10`).",
        "",
        "### Limitations & Assumptions",
        "- UK market only (`market == 'UK'`, `currency == 'GBP'`); findings must not be extrapolated to Indian market data.",
        "- No unique vehicle identifier (VIN/registration) exists, so exact duplicates and `ford/focus` or `merc/cclass` overlaps cannot be definitively resolved as physical duplicates.",
        "- Collection year is assumed to be `2020` based on dataset range (`max valid year = 2020`).",
        "",
    ]
    return "\n".join(lines)


def main():
    """Execute the consolidated UK EDA pipeline and write report and figures."""
    print("\nAUTO VALUE AI - UK EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    df, in_file_dup_mask, file_summaries = load_processed_uk_data()
    print(f"Loaded {len(file_summaries)} datasets | Total rows: {len(df):,} | Columns: {df.shape[1]}")

    overview = compute_overview_metrics(df)
    print(f"Brands: {overview['unique_brands']} | Models: {overview['unique_models']} | Memory: {overview['memory_mb']:.2f} MB")

    price_info = compute_price_analysis(df)
    year_info = compute_year_age_analysis(df)
    mileage_info = compute_mileage_analysis(df)
    engine_info = compute_engine_analysis(df)
    tax_mpg_info = compute_tax_mpg_analysis(df)
    corr_info = compute_correlations(df)
    anomaly_df = compute_anomaly_sensitivity(df, in_file_dup_mask)
    dup_overlap = compute_duplicate_overlap_metrics(df, in_file_dup_mask)

    charts = generate_charts(
        df,
        overview,
        price_info,
        year_info,
        mileage_info,
        engine_info,
        tax_mpg_info,
        corr_info,
        anomaly_df,
    )
    print(f"Generated {len(charts)} charts in: {FIGURES_DIR}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        build_eda_report(
            file_summaries,
            overview,
            price_info,
            year_info,
            mileage_info,
            engine_info,
            tax_mpg_info,
            corr_info,
            anomaly_df,
            dup_overlap,
            charts,
        ),
        encoding="utf-8",
    )
    print(f"EDA report saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"EDA FAILED: {error}", file=sys.stderr)
        sys.exit(1)
