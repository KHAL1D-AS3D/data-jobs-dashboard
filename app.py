from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
APP_DIR = BASE_DIR / "data" / "app"
STATIC_DIR = BASE_DIR / "static_charts"

st.set_page_config(
    page_title="Global Data Jobs & Salaries Explorer (2023)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_plotly(fig, key=None):
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def render_df(df, key=None):
    try:
        st.dataframe(df, width="stretch", hide_index=True, key=key)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, key=key)


def render_image(path: Path, caption: str):
    if path.exists():
        try:
            st.image(str(path), caption=caption, width="stretch")
        except TypeError:
            st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Baseline static image not found at `{path.name}`.")


@st.cache_data(show_spinner="Loading cleaned dataset...")
def load_data():
    slim = pd.read_parquet(APP_DIR / "postings_slim.parquet")
    sal = pd.read_parquet(APP_DIR / "salary_postings.parquet")
    skills_agg = pd.read_parquet(APP_DIR / "skills_agg.parquet")
    sal_skills = pd.read_parquet(APP_DIR / "salary_skills.parquet")

    # Ensure year_month is string for reliable range comparisons across pandas versions
    for frame in (slim, sal, skills_agg):
        frame["year_month"] = frame["year_month"].astype(str)

    return slim, sal, skills_agg, sal_skills


slim_df, sal_df, skills_agg_df, sal_skills_df = load_data()

all_roles = sorted(slim_df["job_title_short"].astype(str).unique().tolist())
all_countries = sorted(slim_df["job_country"].astype(str).unique().tolist())
all_months = sorted(slim_df["year_month"].unique().tolist())
all_categories = sorted(skills_agg_df["skill_category"].astype(str).unique().tolist())
GLOBAL_MEDIAN_SALARY = float(sal_df["salary_year_avg"].median())

# ------------------------------------------------------------------
# SIDEBAR — GLOBAL LINKED CONTROLS
# ------------------------------------------------------------------
st.sidebar.title("Filters")
st.sidebar.caption("Every filter below updates KPIs and charts across all tabs.")

selected_roles = st.sidebar.multiselect(
    "Job Roles",
    options=all_roles,
    default=all_roles,
)

selected_countries = st.sidebar.multiselect(
    "Countries (leave empty = All)",
    options=all_countries,
    default=[],
    placeholder="All countries",
)

month_start, month_end = st.sidebar.select_slider(
    "Posting Month Range (2023)",
    options=all_months,
    value=(all_months[0], all_months[-1]),
)

work_mode = st.sidebar.radio(
    "Work Arrangement",
    options=["All", "Remote only", "On-site / Not listed"],
    index=0,
)

hide_outliers = st.sidebar.checkbox(
    "Exclude IQR salary outliers (< $15k or > $240k)",
    value=False,
    help="Hides the 416 extreme yearly salary records flagged during cleaning.",
)

top_n_skills = st.sidebar.slider(
    "Top N skills to show",
    min_value=5,
    max_value=30,
    value=15,
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Dataset:** `lukebarousse/data_jobs` (2023)  \n"
    f"**Clean Postings:** {len(slim_df):,}  \n"
    f"**Yearly Salary Rows:** {len(sal_df):,}  \n"
    "**Author:** Khalid As'ad (202310190)"
)

# ------------------------------------------------------------------
# APPLY GLOBAL FILTERS
# ------------------------------------------------------------------
def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    mask = (df["year_month"] >= month_start) & (df["year_month"] <= month_end)
    if selected_roles:
        mask &= df["job_title_short"].isin(selected_roles)
    else:
        return df.iloc[0:0].copy()

    if selected_countries:
        mask &= df["job_country"].isin(selected_countries)

    if work_mode == "Remote only":
        mask &= df["job_work_from_home"] == True  # noqa: E712
    elif work_mode == "On-site / Not listed":
        mask &= df["job_work_from_home"] == False  # noqa: E712

    return df.loc[mask].copy()


slim_f = apply_filters(slim_df)
sal_f = apply_filters(sal_df)
outliers_hidden_count = 0
if hide_outliers and not sal_f.empty:
    outliers_hidden_count = int(sal_f["is_salary_outlier"].sum())
    sal_f = sal_f.loc[~sal_f["is_salary_outlier"]].copy()

skills_f = apply_filters(skills_agg_df)

# ------------------------------------------------------------------
# HEADER & KPI STRIP
# ------------------------------------------------------------------
st.title("Global Data Jobs & Salaries Explorer (2023)")
st.markdown(
    "Interactive analysis of **784,897 cleaned global data job postings**, "
    "**21,997 disclosed annual salaries**, and **252 extracted technical skills**."
)

if slim_f.empty:
    st.warning("No postings match the current filters. Select at least one role or widen your filters.")
    st.stop()

total_postings = len(slim_f)
remote_pct = (slim_f["job_work_from_home"].mean() * 100) if total_postings else 0.0
sal_count = len(sal_f)
sal_share = (sal_count / total_postings * 100) if total_postings else 0.0
median_sal = float(sal_f["salary_year_avg"].median()) if sal_count else np.nan
total_with_skills = int(slim_f["has_skills"].sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Postings", f"{total_postings:,}")
k2.metric("Remote Share", f"{remote_pct:.1f}%")
k3.metric("Yearly Salary Records", f"{sal_count:,}", f"{sal_share:.1f}% of postings")
k4.metric(
    "Median Annual Salary",
    f"${median_sal:,.0f}" if not np.isnan(median_sal) else "N/A",
    f"Global baseline: ${GLOBAL_MEDIAN_SALARY:,.0f}",
)
if hide_outliers and outliers_hidden_count > 0:
    st.caption(f"Outlier toggle active: hiding **{outliers_hidden_count:,}** IQR-flagged salary records in this cohort.")

# ------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Overview & Static Conversions",
    "Salaries & Geography",
    "Skill Trends",
    "Skill ROI Matrix — Khalid As'ad (202310190)",
])

# ==================================================================
# TAB 1 — OVERVIEW & STATIC-TO-INTERACTIVE CONVERSIONS
# ==================================================================
with tab1:
    col_left, col_right = st.columns(2)

    # Converted Static Chart 1: Median Annual Salary by Role
    with col_left:
        st.subheader("Converted Chart 1: Median Annual Salary by Role")
        if sal_f.empty:
            st.info("No disclosed yearly salaries for the selected filters.")
        else:
            role_stats = (
                sal_f.groupby("job_title_short", observed=True)["salary_year_avg"]
                .agg(
                    median="median",
                    mean="mean",
                    p25=lambda s: s.quantile(0.25),
                    p75=lambda s: s.quantile(0.75),
                    count="count",
                )
                .reset_index()
            )
            role_stats["job_title_short"] = role_stats["job_title_short"].astype(str)
            role_stats = role_stats.sort_values("median", ascending=True)

            fig1 = px.bar(
                role_stats,
                x="median",
                y="job_title_short",
                orientation="h",
                color="median",
                color_continuous_scale="Blues",
                text=role_stats["median"].map(lambda v: f"${v:,.0f}"),
                custom_data=["mean", "p25", "p75", "count"],
                labels={"median": "Median Annual Salary (USD)", "job_title_short": ""},
                title="Interactive Median Annual Salary by Role (USD)",
            )
            fig1.update_traces(
                textposition="outside",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Median: $%{x:,.0f}<br>"
                    "Mean: $%{customdata[0]:,.0f}<br>"
                    "IQR (P25–P75): $%{customdata[1]:,.0f} – $%{customdata[2]:,.0f}<br>"
                    "Postings (n): %{customdata[3]:,}<extra></extra>"
                ),
            )
            fig1.update_layout(
                coloraxis_showscale=False,
                template="plotly_white",
                height=440,
                margin=dict(l=10, r=60, t=50, b=30),
                xaxis_range=[0, role_stats["median"].max() * 1.25],
            )
            render_plotly(fig1, key="chart_conv_1")

            with st.expander("Compare with original static chart (Matplotlib)"):
                render_image(
                    STATIC_DIR / "chart1_median_salary_by_role.png",
                    "Original static Matplotlib chart converted above.",
                )

    # Converted Static Chart 2: Top N Requested Skills (% of Postings with Skills)
    with col_right:
        st.subheader(f"Converted Chart 2: Top {top_n_skills} Requested Skills")
        if skills_f.empty or total_with_skills == 0:
            st.info("No skill listings match the current filters.")
        else:
            sk_totals = (
                skills_f.groupby(["skill", "skill_category"], observed=True)["postings"]
                .sum()
                .reset_index()
            )
            sk_totals["skill"] = sk_totals["skill"].astype(str)
            sk_totals["skill_category"] = sk_totals["skill_category"].astype(str)
            sk_totals["share_pct"] = (sk_totals["postings"] / total_with_skills) * 100
            top_sk = (
                sk_totals.sort_values("postings", ascending=False)
                .head(top_n_skills)
                .sort_values("postings", ascending=True)
            )

            fig2 = px.bar(
                top_sk,
                x="share_pct",
                y="skill",
                orientation="h",
                color="skill_category",
                text=top_sk["share_pct"].map(lambda v: f"{v:.1f}%"),
                custom_data=["postings", "skill_category"],
                labels={
                    "share_pct": "Share of Postings Listing Skills (%)",
                    "skill": "",
                    "skill_category": "Category",
                },
                title=f"Interactive Top {top_n_skills} Skills (% of Postings with Skills)",
            )
            fig2.update_traces(
                textposition="outside",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Share: %{x:.2f}%<br>"
                    "Mentions: %{customdata[0]:,}<br>"
                    "Category: %{customdata[1]}<extra></extra>"
                ),
            )
            fig2.update_layout(
                template="plotly_white",
                height=440,
                margin=dict(l=10, r=55, t=50, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="left", x=0),
                xaxis_range=[0, top_sk["share_pct"].max() * 1.22],
            )
            render_plotly(fig2, key="chart_conv_2")

            with st.expander("Compare with original static chart (Seaborn)"):
                render_image(
                    STATIC_DIR / "chart2_top_skills_demand.png",
                    "Original static Seaborn chart converted above.",
                )

    st.divider()
    st.subheader("Monthly Posting Volume & Remote Share")
    monthly = (
        slim_f.groupby("year_month", observed=True)
        .agg(
            postings=("job_id", "count"),
            remote_pct=("job_work_from_home", lambda s: s.mean() * 100),
            salary_share=("has_yearly_salary", lambda s: s.mean() * 100),
        )
        .reset_index()
        .sort_values("year_month")
    )

    m_left, m_right = st.columns(2)
    with m_left:
        fig_vol = px.area(
            monthly,
            x="year_month",
            y="postings",
            markers=True,
            labels={"year_month": "Month", "postings": "Job Postings"},
            title="Monthly Job Posting Volume",
        )
        fig_vol.update_layout(template="plotly_white", height=340)
        render_plotly(fig_vol, key="chart_monthly_vol")

    with m_right:
        fig_rem = px.line(
            monthly,
            x="year_month",
            y="remote_pct",
            markers=True,
            labels={"year_month": "Month", "remote_pct": "Remote Share (%)"},
            title="Monthly Remote Posting Share (%)",
        )
        fig_rem.update_traces(line_color="#e67e22", line_width=2.5)
        fig_rem.update_layout(template="plotly_white", height=340, yaxis_ticksuffix="%")
        render_plotly(fig_rem, key="chart_monthly_rem")

# ==================================================================
# TAB 2 — SALARIES & GEOGRAPHY
# ==================================================================
with tab2:
    st.subheader("Annual Salary Spread by Role")
    if sal_f.empty:
        st.info("No salary data available for the selected filters.")
    else:
        role_order = (
            sal_f.groupby("job_title_short", observed=True)["salary_year_avg"]
            .median()
            .sort_values(ascending=False)
            .index.astype(str)
            .tolist()
        )
        box_df = sal_f.copy()
        box_df["job_title_short"] = box_df["job_title_short"].astype(str)

        fig_box = px.box(
            box_df,
            x="job_title_short",
            y="salary_year_avg",
            color="job_title_short",
            category_orders={"job_title_short": role_order},
            points="outliers",
            hover_data={"company_name": True, "job_country": True, "job_title": True},
            labels={"job_title_short": "", "salary_year_avg": "Annual Salary (USD)"},
            title="Distribution of Yearly Salaries by Role (hover outlier dots for details)",
        )
        fig_box.update_layout(
            template="plotly_white",
            showlegend=False,
            height=430,
            xaxis_tickangle=-25,
            yaxis_tickprefix="$",
        )
        render_plotly(fig_box, key="chart_sal_box")

    st.divider()
    g_left, g_right = st.columns([1.3, 1])

    with g_left:
        map_metric = st.radio(
            "World Map Metric",
            options=["Total Postings", "Median Annual Salary (USD)"],
            horizontal=True,
        )
        country_post = (
            slim_f.groupby("job_country", observed=True)["job_id"]
            .count()
            .reset_index(name="postings")
        )
        country_post["job_country"] = country_post["job_country"].astype(str)

        if not sal_f.empty:
            country_sal = (
                sal_f.groupby("job_country", observed=True)["salary_year_avg"]
                .agg(median_salary="median", salary_count="count")
                .reset_index()
            )
            country_sal["job_country"] = country_sal["job_country"].astype(str)
            geo_df = country_post.merge(country_sal, on="job_country", how="left")
        else:
            geo_df = country_post.assign(median_salary=np.nan, salary_count=0)

        geo_df = geo_df[geo_df["job_country"] != "Unknown"].copy()

        if map_metric == "Total Postings":
            fig_map = px.choropleth(
                geo_df,
                locations="job_country",
                locationmode="country names",
                color="postings",
                hover_name="job_country",
                hover_data={"postings": ":,", "median_salary": ":$,.0f", "salary_count": ":,"},
                color_continuous_scale="Blues",
                title="Global Job Demand by Country",
            )
        else:
            geo_sal = geo_df.dropna(subset=["median_salary"]).copy()
            if geo_sal.empty:
                st.info("No country salary records available for the map.")
                fig_map = None
            else:
                fig_map = px.choropleth(
                    geo_sal,
                    locations="job_country",
                    locationmode="country names",
                    color="median_salary",
                    hover_name="job_country",
                    hover_data={"postings": ":,", "median_salary": ":$,.0f", "salary_count": ":,"},
                    color_continuous_scale="Viridis",
                    title="Median Annual Salary (USD) by Country",
                )
        if fig_map is not None:
            fig_map.update_layout(
                template="plotly_white",
                height=420,
                margin=dict(l=0, r=0, t=45, b=0),
                geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
            )
            render_plotly(fig_map, key="chart_world_map")
            st.caption("Built-in Plotly country matching may omit a small number of non-standard territory labels.")

    with g_right:
        st.subheader("Top 15 Countries by Posting Volume")
        top_c = geo_df.sort_values("postings", ascending=False).head(15).sort_values("postings", ascending=True)
        fig_c = px.bar(
            top_c,
            x="postings",
            y="job_country",
            orientation="h",
            color="postings",
            color_continuous_scale="Teal",
            custom_data=["median_salary"],
            labels={"postings": "Postings", "job_country": ""},
            title="Top 15 Hiring Markets",
        )
        fig_c.update_traces(
            hovertemplate="<b>%{y}</b><br>Postings: %{x:,}<br>Median Salary: $%{customdata[0]:,.0f}<extra></extra>"
        )
        fig_c.update_layout(coloraxis_showscale=False, template="plotly_white", height=420)
        render_plotly(fig_c, key="chart_top_countries")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top 10 Posting Sources (job_via)")
        via_df = (
            slim_f["job_via"]
            .astype(str)
            .value_counts()
            .head(10)
            .sort_values(ascending=True)
            .reset_index()
        )
        via_df.columns = ["job_via", "postings"]
        fig_via = px.bar(
            via_df,
            x="postings",
            y="job_via",
            orientation="h",
            color_discrete_sequence=["#636EFA"],
            labels={"postings": "Postings", "job_via": ""},
            title="Where Jobs Were Posted",
        )
        fig_via.update_layout(template="plotly_white", height=340)
        render_plotly(fig_via, key="chart_via")

    with c2:
        st.subheader("Degree Requirement Mention vs. Pay")
        deg_post = (
            slim_f.groupby("job_no_degree_mention", observed=True)["job_id"]
            .count()
            .reset_index(name="postings")
        )
        deg_post["label"] = np.where(
            deg_post["job_no_degree_mention"], "No Degree Mentioned", "Degree Mentioned / Default"
        )
        if not sal_f.empty:
            deg_sal = (
                sal_f.groupby("job_no_degree_mention", observed=True)["salary_year_avg"]
                .median()
                .reset_index(name="median_salary")
            )
            deg_post = deg_post.merge(deg_sal, on="job_no_degree_mention", how="left")
        else:
            deg_post["median_salary"] = np.nan

        fig_deg = px.bar(
            deg_post,
            x="label",
            y="postings",
            color="label",
            text=deg_post["postings"].map(lambda v: f"{v:,}"),
            custom_data=["median_salary"],
            labels={"label": "", "postings": "Postings"},
            title="Postings by Degree Mention Flag",
        )
        fig_deg.update_traces(
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Postings: %{y:,}<br>Median Salary: $%{customdata[0]:,.0f}<extra></extra>",
        )
        fig_deg.update_layout(template="plotly_white", showlegend=False, height=340)
        render_plotly(fig_deg, key="chart_deg")

# ==================================================================
# TAB 3 — SKILL DEMAND TRENDS
# ==================================================================
with tab3:
    st.subheader("Skill Categories & Monthly Trends")
    if skills_f.empty:
        st.info("No skill rows match the current filters.")
    else:
        cat_choice = st.multiselect(
            "Filter Skill Categories",
            options=all_categories,
            default=all_categories,
        )
        sk_cat_f = skills_f[skills_f["skill_category"].isin(cat_choice)].copy() if cat_choice else skills_f.iloc[0:0].copy()

        if sk_cat_f.empty:
            st.warning("Select at least one skill category.")
        else:
            s_left, s_right = st.columns([1, 1.6])
            with s_left:
                cat_sum = (
                    sk_cat_f.groupby("skill_category", observed=True)["postings"]
                    .sum()
                    .reset_index()
                )
                cat_sum["skill_category"] = cat_sum["skill_category"].astype(str)
                cat_sum = cat_sum.sort_values("postings", ascending=True)
                fig_cat = px.bar(
                    cat_sum,
                    x="postings",
                    y="skill_category",
                    orientation="h",
                    color="postings",
                    color_continuous_scale="Purples",
                    labels={"postings": "Total Skill Mentions", "skill_category": ""},
                    title="Mentions by Skill Category",
                )
                fig_cat.update_layout(coloraxis_showscale=False, template="plotly_white", height=400)
                render_plotly(fig_cat, key="chart_skill_cats")

            with s_right:
                ranked_skills = (
                    sk_cat_f.groupby("skill", observed=True)["postings"]
                    .sum()
                    .sort_values(ascending=False)
                    .index.astype(str)
                    .tolist()
                )
                compare_skills = st.multiselect(
                    "Compare Skills Over Time",
                    options=ranked_skills[:60],
                    default=ranked_skills[:5],
                    max_selections=8,
                )
                if compare_skills:
                    sk_month = (
                        sk_cat_f[sk_cat_f["skill"].isin(compare_skills)]
                        .groupby(["year_month", "skill"], observed=True)["postings"]
                        .sum()
                        .reset_index()
                    )
                    sk_month["skill"] = sk_month["skill"].astype(str)
                    sk_month = sk_month.sort_values("year_month")
                    fig_trend = px.line(
                        sk_month,
                        x="year_month",
                        y="postings",
                        color="skill",
                        markers=True,
                        labels={"year_month": "Month", "postings": "Postings Mentioning Skill", "skill": "Skill"},
                        title="Monthly Skill Demand Comparison",
                    )
                    fig_trend.update_layout(template="plotly_white", height=400)
                    render_plotly(fig_trend, key="chart_skill_trend")
                else:
                    st.info("Pick one or more skills above to plot monthly demand.")

            st.subheader("Top Skills Summary Table")
            sk_table = (
                sk_cat_f.groupby(["skill", "skill_category"], observed=True)["postings"]
                .sum()
                .reset_index()
            )
            sk_table["skill"] = sk_table["skill"].astype(str)
            sk_table["skill_category"] = sk_table["skill_category"].astype(str)
            sk_table["share_pct"] = (
                (sk_table["postings"] / total_with_skills * 100).round(2) if total_with_skills else 0.0
            )
            sk_table = sk_table.sort_values("postings", ascending=False).head(50)
            sk_table.columns = ["Skill", "Category", "Postings", "% of Skill-Listed Postings"]
            render_df(sk_table, key="df_skills_summary")

# ==================================================================
# TAB 4 — INDIVIDUAL COMPONENT (Khalid As'ad – 202310190)
# ==================================================================
with tab4:
    st.subheader("Individual Component: Skill Demand vs. Median Pay ROI Matrix")
    st.info(
        "**Student:** Khalid As'ad  |  **University ID:** 202310190  \n"
        "Identifies which technical skills sit in the **High-Demand / High-Pay** quadrant versus "
        "**Niche High-Pay** or **Commodity** skills within the currently filtered job cohort."
    )

    if sal_f.empty:
        st.warning("No yearly salary records match the current sidebar filters. Widen your filters to render the matrix.")
    else:
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.4, 1.2, 1])
        min_sal_n = ctrl1.slider("Min salary postings per skill", 5, 250, 25, step=5)
        roi_cats = ctrl2.multiselect(
            "Highlight categories",
            options=all_categories,
            default=all_categories,
            key="roi_cats",
        )
        benchmark_mode = ctrl3.radio(
            "Pay Benchmark",
            options=["Filtered cohort median", "Global $115k median"],
            index=0,
        )
        max_labels = ctrl4.slider("Direct chart labels", 0, 20, 10)

        cohort_median = float(sal_f["salary_year_avg"].median())
        benchmark = cohort_median if benchmark_mode == "Filtered cohort median" else GLOBAL_MEDIAN_SALARY

        merged_roi = sal_skills_df.merge(
            sal_f[["job_id", "salary_year_avg"]],
            on="job_id",
            how="inner",
        )
        if roi_cats:
            merged_roi = merged_roi[merged_roi["skill_category"].isin(roi_cats)].copy()

        if merged_roi.empty:
            st.info("No skill-salary matches found for the selected categories and filters.")
        else:
            roi = (
                merged_roi.groupby(["skill", "skill_category"], observed=True)["salary_year_avg"]
                .agg(median_salary="median", mean_salary="mean", sal_postings="count")
                .reset_index()
            )
            roi["skill"] = roi["skill"].astype(str)
            roi["skill_category"] = roi["skill_category"].astype(str)
            roi = roi[roi["sal_postings"] >= min_sal_n].copy()

            if roi.empty:
                st.warning(f"No skills meet the minimum of {min_sal_n} salary-disclosed postings. Lower the slider.")
            else:
                roi["demand_pct"] = (roi["sal_postings"] / len(sal_f)) * 100
                roi["salary_lift"] = roi["median_salary"] - benchmark
                roi["lift_pct"] = (roi["salary_lift"] / benchmark) * 100

                x_mid = float(roi["demand_pct"].median())
                roi["quadrant"] = np.select(
                    [
                        (roi["demand_pct"] >= x_mid) & (roi["median_salary"] >= benchmark),
                        (roi["demand_pct"] < x_mid) & (roi["median_salary"] >= benchmark),
                        (roi["demand_pct"] >= x_mid) & (roi["median_salary"] < benchmark),
                    ],
                    [
                        "Core High-Pay",
                        "Niche High-Pay",
                        "Core Commodity",
                    ],
                    default="Emerging / Lower-Pay",
                )

                roi = roi.sort_values("sal_postings", ascending=False).reset_index(drop=True)
                roi["label"] = np.where(roi.index < max_labels, roi["skill"], "")

                fig_roi = px.scatter(
                    roi,
                    x="demand_pct",
                    y="median_salary",
                    size="sal_postings",
                    color="skill_category",
                    text="label",
                    size_max=46,
                    custom_data=["skill", "sal_postings", "mean_salary", "salary_lift", "lift_pct", "quadrant"],
                    labels={
                        "demand_pct": "Share of Salary-Disclosed Postings (%)",
                        "median_salary": "Median Annual Salary (USD)",
                        "skill_category": "Category",
                    },
                    title="Skill Demand vs. Median Pay ROI Matrix — Khalid As'ad (202310190)",
                )
                fig_roi.update_traces(
                    textposition="top center",
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Quadrant: %{customdata[5]}<br>"
                        "Demand Share: %{x:.2f}% (n=%{customdata[1]:,})<br>"
                        "Median Salary: $%{y:,.0f}<br>"
                        "Mean Salary: $%{customdata[2]:,.0f}<br>"
                        "Lift vs. Benchmark: $%{customdata[3]:+,.0f} (%{customdata[4]:+.1f}%)<extra></extra>"
                    ),
                )
                fig_roi.add_hline(
                    y=benchmark,
                    line_dash="dash",
                    line_color="#555555",
                    annotation_text=f"Pay benchmark: ${benchmark:,.0f}",
                    annotation_position="top right",
                )
                fig_roi.add_vline(
                    x=x_mid,
                    line_dash="dash",
                    line_color="#555555",
                    annotation_text=f"Median demand: {x_mid:.1f}%",
                    annotation_position="top left",
                )
                fig_roi.update_layout(
                    template="plotly_white",
                    height=540,
                    yaxis_tickprefix="$",
                    xaxis_ticksuffix="%",
                )
                render_plotly(fig_roi, key="chart_roi_individual")

                # Linked bottom row: Salary lift bar + Skill posting inspector
                b_left, b_right = st.columns([1.1, 1])
                with b_left:
                    top_lift = roi.sort_values("salary_lift", ascending=False).head(15).sort_values("salary_lift", ascending=True)
                    fig_lift = px.bar(
                        top_lift,
                        x="salary_lift",
                        y="skill",
                        orientation="h",
                        color="quadrant",
                        custom_data=["median_salary", "sal_postings"],
                        labels={"salary_lift": "Median Salary Lift vs. Benchmark (USD)", "skill": "", "quadrant": "Quadrant"},
                        title="Top 15 Highest-Lift Skills — Khalid As'ad (202310190)",
                    )
                    fig_lift.update_traces(
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Lift: $%{x:+,.0f}<br>"
                            "Median Salary: $%{customdata[0]:,.0f}<br>"
                            "n = %{customdata[1]:,}<extra></extra>"
                        )
                    )
                    fig_lift.update_layout(template="plotly_white", height=420, xaxis_tickprefix="$")
                    render_plotly(fig_lift, key="chart_lift_individual")

                with b_right:
                    st.markdown("**Inspect Sample Postings for Any Skill**")
                    picked_skill = st.selectbox(
                        "Select a skill from the matrix",
                        options=sorted(roi["skill"].tolist()),
                    )
                    match_ids = merged_roi.loc[merged_roi["skill"] == picked_skill, "job_id"].unique()
                    samples = (
                        sal_f[sal_f["job_id"].isin(match_ids)]
                        .sort_values("salary_year_avg", ascending=False)
                        .head(25)[["job_title_short", "job_title", "company_name", "job_country", "salary_year_avg"]]
                        .copy()
                    )
                    samples.columns = ["Role Group", "Job Title", "Company", "Country", "Yearly Salary (USD)"]
                    samples["Yearly Salary (USD)"] = samples["Yearly Salary (USD)"].map(lambda v: f"${v:,.0f}")
                    render_df(samples, key="df_roi_samples")