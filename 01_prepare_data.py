import ast
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAW_PATH = Path("data/raw/data_jobs.csv")
APP_DIR = Path("data/app")
PBI_DIR = Path("data/powerbi")
CHART_DIR = Path("static_charts")

for d in (APP_DIR, PBI_DIR, CHART_DIR):
    d.mkdir(parents=True, exist_ok=True)

MIN_SKILL_COUNT_APP = 100   # Keeps Streamlit files compact & drops typo noise
MIN_SKILL_COUNT_PBI = 100   # Lower to 25 if you want rarer skills in Power BI

def safe_parse_list(val):
    if not isinstance(val, str):
        return []
    try:
        parsed = ast.literal_eval(val)
        return [str(s).strip().lower() for s in parsed] if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []

def safe_parse_dict(val):
    if not isinstance(val, str):
        return {}
    try:
        parsed = ast.literal_eval(val)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}

print("1) Loading raw dataset...")
df = pd.read_csv(RAW_PATH)
print(f"   Raw shape: {df.shape}")
print("   Missing values per column:")
print(df.isna().sum()[df.isna().sum() > 0].to_string())

# Parse dates & numeric salaries
df["job_posted_date"] = pd.to_datetime(df["job_posted_date"], errors="coerce")
df["salary_year_avg"] = pd.to_numeric(df["salary_year_avg"], errors="coerce")
df["salary_hour_avg"] = pd.to_numeric(df["salary_hour_avg"], errors="coerce")

# Drop exact duplicates & posting-level duplicates
exact_dups = df.duplicated().sum()
df = df.drop_duplicates()

posting_key = ["job_title", "company_name", "job_location", "job_posted_date"]
posting_dups = df.duplicated(subset=posting_key).sum()
df = df.drop_duplicates(subset=posting_key)

# Drop rows missing essential keys
df = df.dropna(subset=["job_title_short", "job_posted_date"]).copy()
df = df.reset_index(drop=True)
df["job_id"] = np.arange(1, len(df) + 1, dtype=np.int32)

print(f"\n2) Cleaning summary:")
print(f"   Exact duplicates removed: {exact_dups:,}")
print(f"   Posting-key duplicates removed: {posting_dups:,}")
print(f"   Clean shape: {df.shape}")

# Standardize text & categorical fields
for col, fallback in [
    ("job_country", "Unknown"),
    ("company_name", "Unknown"),
    ("job_schedule_type", "Not specified"),
    ("job_via", "Unknown"),
    ("job_location", "Unknown"),
]:
    df[col] = df[col].fillna(fallback).astype(str).str.strip()
    df.loc[df[col] == "", col] = fallback

for bcol in ["job_work_from_home", "job_no_degree_mention", "job_health_insurance"]:
    df[bcol] = df[bcol].fillna(False).astype(bool)

# Derived date & salary flags
df["posted_date"] = df["job_posted_date"].dt.date
df["posted_month"] = df["job_posted_date"].dt.month.astype(np.int8)
df["year_month"] = df["job_posted_date"].dt.strftime("%Y-%m")
df["has_yearly_salary"] = df["salary_year_avg"].notna()

# Flag extreme salary outliers via IQR (keeps real exec pay transparent)
sal_vals = df.loc[df["has_yearly_salary"], "salary_year_avg"]
q1, q3 = sal_vals.quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
lower_fence = max(15000.0, q1 - 1.5 * iqr)
df["is_salary_outlier"] = df["has_yearly_salary"] & (
    (df["salary_year_avg"] < lower_fence) | (df["salary_year_avg"] > upper_fence)
)
print(
    f"   Yearly salary rows: {len(sal_vals):,} | "
    f"Median: ${sal_vals.median():,.0f} | "
    f"IQR outlier fence: [${lower_fence:,.0f}, ${upper_fence:,.0f}] | "
    f"Flagged outliers: {df['is_salary_outlier'].sum():,}"
)

# Parse skills & build skill -> category map from job_type_skills
print("\n3) Parsing skills & skill categories...")
skill_to_cat = {}
for raw_dict in df["job_type_skills"].dropna().unique():
    d = safe_parse_dict(raw_dict)
    for cat, items in d.items():
        if isinstance(items, list):
            for s in items:
                s_clean = str(s).strip().lower()
                if s_clean and s_clean not in skill_to_cat:
                    skill_to_cat[s_clean] = str(cat).strip()

df["skills_list"] = df["job_skills"].apply(safe_parse_list)
df["has_skills"] = df["skills_list"].str.len() > 0

# Explode skills once for both Streamlit & Power BI exports
skills_exploded = df[["job_id", "year_month", "job_title_short", "job_country",
                      "job_work_from_home", "salary_year_avg", "skills_list"]].explode("skills_list")
skills_exploded = skills_exploded.dropna(subset=["skills_list"]).rename(columns={"skills_list": "skill"})
skills_exploded = skills_exploded[skills_exploded["skill"] != ""]
skills_exploded["skill_category"] = skills_exploded["skill"].map(skill_to_cat).fillna("other")

# Remove duplicate skill entries within the same job posting
skills_exploded = skills_exploded.drop_duplicates(subset=["job_id", "skill"])
skill_counts_global = skills_exploded["skill"].value_counts()
print(f"   Unique skills extracted: {len(skill_counts_global):,}")
print(f"   Total posting-skill links: {len(skills_exploded):,}")

# ------------------------------------------------------------------
# A) STREAMLIT APP EXPORTS (compact Parquet for low RAM & fast load)
# ------------------------------------------------------------------
print("\n4) Writing lightweight Parquet files for Streamlit...")
slim_cols = [
    "job_id", "job_title_short", "job_country", "job_schedule_type",
    "job_work_from_home", "job_no_degree_mention", "job_health_insurance",
    "posted_date", "year_month", "posted_month",
    "has_yearly_salary", "salary_year_avg", "is_salary_outlier", "job_via", "has_skills",
]
df_slim = df[slim_cols].copy()
for c in ["job_title_short", "job_country", "job_schedule_type", "year_month", "job_via"]:
    df_slim[c] = df_slim[c].astype("category")
df_slim["salary_year_avg"] = df_slim["salary_year_avg"].astype("float32")
df_slim["posted_date"] = pd.to_datetime(df_slim["posted_date"])
df_slim.to_parquet(APP_DIR / "postings_slim.parquet", index=False)

# Salary-only detailed table (small ~22k rows, great for drill-down & scatter hover)
df_sal = df.loc[df["has_yearly_salary"], [
    "job_id", "job_title_short", "job_title", "company_name", "job_country",
    "job_location", "job_schedule_type", "job_work_from_home",
    "job_no_degree_mention", "job_health_insurance", "posted_date",
    "year_month", "salary_year_avg", "is_salary_outlier", "job_skills",
]].copy()
df_sal["salary_year_avg"] = df_sal["salary_year_avg"].astype("float32")
df_sal["posted_date"] = pd.to_datetime(df_sal["posted_date"])
df_sal.to_parquet(APP_DIR / "salary_postings.parquet", index=False)

# Pre-aggregated skill demand cube (fast interactive filtering across all 785k rows)
keep_skills_app = skill_counts_global[skill_counts_global >= MIN_SKILL_COUNT_APP].index
sk_app = skills_exploded[skills_exploded["skill"].isin(keep_skills_app)].copy()

skills_agg = (
    sk_app.groupby(
        ["year_month", "job_title_short", "job_country", "job_work_from_home", "skill", "skill_category"],
        observed=True,
    )
    .agg(postings=("job_id", "count"))
    .reset_index()
)
for c in ["year_month", "job_title_short", "job_country", "skill", "skill_category"]:
    skills_agg[c] = skills_agg[c].astype("category")
skills_agg["postings"] = skills_agg["postings"].astype("int32")
skills_agg.to_parquet(APP_DIR / "skills_agg.parquet", index=False)

# Exploded salary-skills table (tiny, exact medians inside Streamlit!)
sk_sal = sk_app.dropna(subset=["salary_year_avg"])[["job_id", "skill", "skill_category"]].copy()
sk_sal["skill"] = sk_sal["skill"].astype("category")
sk_sal["skill_category"] = sk_sal["skill_category"].astype("category")
sk_sal.to_parquet(APP_DIR / "salary_skills.parquet", index=False)

# ------------------------------------------------------------------
# B) POWER BI STAR-SCHEMA CSV EXPORTS
# ------------------------------------------------------------------
print("5) Writing Star-Schema CSVs for Power BI...")
# DimDate
date_range = pd.date_range(df["posted_date"].min(), df["posted_date"].max(), freq="D")
dim_date = pd.DataFrame({
    "Date": date_range.date,
    "Year": date_range.year,
    "Quarter": "Q" + date_range.quarter.astype(str),
    "MonthNo": date_range.month,
    "MonthName": date_range.strftime("%B"),
    "MonthShort": date_range.strftime("%b"),
    "YearMonth": date_range.strftime("%Y-%m"),
    "DayOfWeek": date_range.strftime("%A"),
})
dim_date.to_csv(PBI_DIR / "DimDate.csv", index=False)

# DimRole
roles = sorted(df["job_title_short"].unique())
dim_role = pd.DataFrame({"role_id": range(1, len(roles) + 1), "job_title_short": roles})
dim_role.to_csv(PBI_DIR / "DimRole.csv", index=False)

# DimCountry
countries = sorted(df["job_country"].unique())
dim_country = pd.DataFrame({"country_id": range(1, len(countries) + 1), "job_country": countries})
dim_country.to_csv(PBI_DIR / "DimCountry.csv", index=False)

# DimSkill
keep_skills_pbi = skill_counts_global[skill_counts_global >= MIN_SKILL_COUNT_PBI].index.tolist()
dim_skill = pd.DataFrame({
    "skill_id": range(1, len(keep_skills_pbi) + 1),
    "skill_name": keep_skills_pbi,
})
dim_skill["skill_category"] = dim_skill["skill_name"].map(skill_to_cat).fillna("other")
dim_skill.to_csv(PBI_DIR / "DimSkill.csv", index=False)

# FactPostings
role_map = dict(zip(dim_role["job_title_short"], dim_role["role_id"]))
country_map = dict(zip(dim_country["job_country"], dim_country["country_id"]))
fact_postings = pd.DataFrame({
    "job_id": df["job_id"],
    "posted_date": df["posted_date"],
    "role_id": df["job_title_short"].map(role_map),
    "country_id": df["job_country"].map(country_map),
    "job_schedule_type": df["job_schedule_type"],
    "job_work_from_home": df["job_work_from_home"].astype(int),
    "job_no_degree_mention": df["job_no_degree_mention"].astype(int),
    "job_health_insurance": df["job_health_insurance"].astype(int),
    "has_yearly_salary": df["has_yearly_salary"].astype(int),
    "salary_year_avg": df["salary_year_avg"],
    "salary_hour_avg": df["salary_hour_avg"],
    "is_salary_outlier": df["is_salary_outlier"].astype(int),
    "job_via": df["job_via"],
    "company_name": df["company_name"],
})
fact_postings.to_csv(PBI_DIR / "FactPostings.csv", index=False)

# FactJobSkills (compact integer bridge table)
skill_map = dict(zip(dim_skill["skill_name"], dim_skill["skill_id"]))
fact_skills = skills_exploded[skills_exploded["skill"].isin(skill_map)][["job_id", "skill"]].copy()
fact_skills["skill_id"] = fact_skills["skill"].map(skill_map).astype(np.int32)
fact_skills[["job_id", "skill_id"]].to_csv(PBI_DIR / "FactJobSkills.csv", index=False)

# ------------------------------------------------------------------
# C) 2 BASELINE STATIC CHARTS (to convert to interactive in Stage 2)
# ------------------------------------------------------------------
print("6) Generating 2 baseline static Matplotlib/Seaborn charts...")
sns.set_theme(style="whitegrid")

# Static Chart 1: Median Annual Salary by Role (USD)
role_sal = (
    df.loc[df["has_yearly_salary"]]
    .groupby("job_title_short")["salary_year_avg"]
    .agg(median="median", count="count")
    .sort_values("median")
    .reset_index()
)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(role_sal["job_title_short"], role_sal["median"], color="#1f77b4")
for bar, cnt in zip(bars, role_sal["count"]):
    w = bar.get_width()
    ax.text(w + 2000, bar.get_y() + bar.get_height() / 2,
            f"${w:,.0f} (n={cnt:,})", va="center", fontsize=9)
ax.set_title("Baseline Static Chart 1: Median Annual Salary by Role (2023)", fontsize=13, fontweight="bold")
ax.set_xlabel("Median Annual Salary (USD)")
ax.set_ylabel("")
ax.set_xlim(0, role_sal["median"].max() * 1.25)
plt.tight_layout()
plt.savefig(CHART_DIR / "chart1_median_salary_by_role.png", dpi=150)
plt.close()

# Static Chart 2: Top 15 Most Requested Skills (% of Postings with Skills)
total_with_skills = int(df["has_skills"].sum())
top15 = skill_counts_global.head(15).sort_values()
top15_pct = (top15 / total_with_skills) * 100
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(x=top15_pct.values, y=top15_pct.index, color="#2ca02c", ax=ax)
for idx, val in enumerate(top15_pct.values):
    ax.text(val + 0.6, idx, f"{val:.1f}%", va="center", fontsize=9)
ax.set_title("Baseline Static Chart 2: Top 15 Requested Skills (% of Postings)", fontsize=13, fontweight="bold")
ax.set_xlabel("Share of Postings Listing Skills (%)")
ax.set_ylabel("")
ax.set_xlim(0, top15_pct.max() * 1.18)
plt.tight_layout()
plt.savefig(CHART_DIR / "chart2_top_skills_demand.png", dpi=150)
plt.close()

print("\nDone! Generated file sizes (MB):")
for folder in (APP_DIR, PBI_DIR, CHART_DIR):
    for f in sorted(folder.iterdir()):
        print(f"   {f}: {f.stat().st_size / (1024 * 1024):.2f} MB")