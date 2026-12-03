"""
app.py - Веб-дашборд (клас WebDashboard) на Streamlit для РГР
«Аналіз впливу способу життя людини на загальний стан здоров'я сну засобами інтелектуального аналізу даних».
Стиль: академічний мінімалізм ("чорним по білому"), жива інтерактивна верифікація.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy import stats

from data_olap import SleepDB
from fuzzy_advisor import FuzzyModule
from ml_timeseries import MLModule
from stats_survival import (
    DEFAULT_COX_COVARIATES,
    DEFAULT_OLS_FEATURES,
    FEATURE_LABELS_UA,
    StatsModule,
)


# Єдиний академічний стиль графіків "чорним по білому"
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#222222",
        "axes.labelcolor": "#111111",
        "axes.titlecolor": "#111111",
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#111111",
        "grid.color": "#DCDCDC",
        "grid.linestyle": ":",
        "grid.linewidth": 0.8,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
    }
)


CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #111111;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8F9FA;
        border-right: 1px solid #D9D9D9;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        max-width: 1320px;
    }
    h1, h2, h3, h4 {
        color: #111111 !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #D9D9D9;
        border-radius: 3px;
        padding: 8px 12px;
    }
    div[data-testid="stMetricLabel"] {
        color: #444444 !important;
        font-size: 0.82rem !important;
    }
    div[data-testid="stMetricValue"] {
        color: #111111 !important;
        font-size: 1.35rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #D9D9D9;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        color: #222222;
        border: 1px solid #D9D9D9;
        border-bottom: none;
        border-radius: 3px 3px 0 0;
        padding: 6px 14px;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #111111 !important;
        color: #FFFFFF !important;
        border-color: #111111 !important;
    }
    .formula-box {
        background-color: #F8F9FA;
        border-left: 3px solid #111111;
        padding: 8px 12px;
        font-family: Consolas, "Courier New", monospace;
        font-size: 0.88rem;
        color: #111111;
        margin: 6px 0 10px 0;
    }
</style>
"""


class WebDashboard:
    """Інтерактивний веб-дашборд системи інтелектуального аналізу здоров'я сну."""

    def __init__(self) -> None:
        base_dir = Path(__file__).resolve().parent
        self.db_path = base_dir / "data" / "sleep_health.db"
        self.csv_path = base_dir / "data" / "Sleep_health_and_lifestyle_dataset.csv"
        self.db = SleepDB(db_path=self.db_path, csv_path=self.csv_path)
        self.fuzzy = FuzzyModule()

        counts = self.db.get_table_counts()
        if counts["Fact_Sleep_Health"] == 0:
            self.db.load_csv_etl(force_reload=True)
            self.fuzzy.populate_db_fuzzy_scores(self.db)

        if "db_version" not in st.session_state:
            st.session_state["db_version"] = 1
        if "last_retrain_info" not in st.session_state:
            st.session_state["last_retrain_info"] = None

    
    # Завантаження даних і бічна панель фільтрів
    
    def _load_full_df(self) -> pd.DataFrame:
        return self.db.get_full_dataframe()

    def _render_sidebar(self, df_all: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        st.sidebar.markdown("### Фільтри вибірки (OLAP Dice)")
        st.sidebar.caption(f"Записів у SQLite: N = {len(df_all)}")

        min_age = int(df_all["Age"].min())
        max_age = int(df_all["Age"].max())
        age_range = st.sidebar.slider(
            "Віковий діапазон (років)",
            min_value=min_age,
            max_value=max_age,
            value=(min_age, max_age),
        )

        all_genders = sorted(df_all["Gender"].dropna().unique().tolist())
        sel_genders = st.sidebar.multiselect("Стать", all_genders, default=all_genders)

        all_disorders = ["None", "Insomnia", "Sleep Apnea"]
        present_disorders = [d for d in all_disorders if d in df_all["Sleep Disorder"].unique()]
        sel_disorders = st.sidebar.multiselect(
            "Діагноз (Sleep Disorder)", present_disorders, default=present_disorders
        )

        all_bmi = sorted(df_all["BMI Category"].dropna().unique().tolist())
        sel_bmi = st.sidebar.multiselect("Категорія ІМТ", all_bmi, default=all_bmi)

        all_occ = sorted(df_all["Occupation"].dropna().unique().tolist())
        sel_occ = st.sidebar.multiselect("Професія (порожньо = усі)", all_occ, default=[])

        df_filtered = self.db.get_full_dataframe(
            gender=sel_genders if sel_genders else None,
            age_range=age_range,
            occupations=sel_occ if sel_occ else None,
            disorders=sel_disorders if sel_disorders else None,
            bmi_categories=sel_bmi if sel_bmi else None,
        )

        st.sidebar.markdown("---")
        st.sidebar.markdown(f"**Активна підмножина:** N = {len(df_filtered)} з {len(df_all)}")

        if st.sidebar.button("Скинути БД до еталону (N=374)", use_container_width=True):
            self.db.load_csv_etl(force_reload=True)
            self.fuzzy.populate_db_fuzzy_scores(self.db)
            st.session_state["db_version"] += 1
            st.session_state["last_retrain_info"] = None
            st.rerun()

        filters_meta = {
            "age_range": age_range,
            "gender": sel_genders,
            "disorders": sel_disorders,
            "bmi": sel_bmi,
            "occupations": sel_occ,
        }
        return df_filtered, filters_meta

    
    # Вкладка 1: Огляд даних, схема "зірка" та OLAP-куб
    
    def _tab_olap(self, df_all: pd.DataFrame, df_sub: pd.DataFrame, filters: Dict[str, Any]) -> None:
        st.subheader("1. Сховище SQLite (схема 'зірка') та OLAP-зрізи")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Вибірка (N)", f"{len(df_sub)}")
        c2.metric("Середній сон", f"{df_sub['Sleep Duration'].mean():.2f} год")
        c3.metric("Середній стрес", f"{df_sub['Stress Level'].mean():.2f} / 10")
        c4.metric(
            "Середній АТ",
            f"{df_sub['Systolic_BP'].mean():.1f}/{df_sub['Diastolic_BP'].mean():.1f}",
        )
        c5.metric(
            "Частка розладів (Target=1)",
            f"{df_sub['Target'].mean() * 100:.2f}% ({int(df_sub['Target'].sum())})",
        )

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            st.markdown("**OLAP Roll-up (узагальнення за виміром)**")
            dim_map = {
                "Вікова когорта (cohort_group)": "cohort_group",
                "Вікова група (age_group)": "age_group",
                "Діагноз (disorder_name)": "disorder_name",
                "Категорія АТ (bp_risk_level)": "bp_risk_level",
                "Рівень активності (activity_tier)": "activity_tier",
                "Категорія ІМТ (bmi_category)": "bmi_category",
                "Професія (occupation)": "occupation",
                "Стать (gender)": "gender",
            }
            sel_dim_lbl = st.selectbox("Вимір Roll-up", list(dim_map.keys()), key="olap_rollup_dim")
            rollup_df = self.db.olap_rollup(dim_map[sel_dim_lbl])
            st.dataframe(rollup_df, use_container_width=True, hide_index=True)

        with col_r:
            st.markdown("**Стан таблиць схеми 'зірка' (SQLite)**")
            counts = self.db.get_table_counts()
            counts_df = pd.DataFrame(
                [{"Таблиця SQLite": k, "Кількість записів": v} for k, v in counts.items()]
            )
            st.dataframe(counts_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.markdown("**OLAP Drill-down (когорта -> вік -> діагноз)**")
            cohorts = sorted(df_all["Cohort Group"].dropna().unique().tolist())
            sel_cohort = st.selectbox("Вікова когорта", cohorts, key="olap_drill_cohort")
            drill_df = self.db.olap_drilldown(sel_cohort)
            st.dataframe(drill_df, use_container_width=True, hide_index=True, height=260)

        with col_d2:
            st.markdown("**OLAP Slice (фіксація одного виміру)**")
            slice_dim = st.selectbox(
                "Вимір Slice",
                ["gender", "bmi_category", "activity_tier", "bp_risk_level"],
                key="olap_slice_dim",
            )
            col_lookup = {
                "gender": "Gender",
                "bmi_category": "BMI Category",
                "activity_tier": "Activity Tier",
                "bp_risk_level": "BP Risk Level",
            }
            slice_vals = sorted(df_all[col_lookup[slice_dim]].dropna().unique().tolist())
            sel_slice_val = st.selectbox("Значення виміру", slice_vals, key="olap_slice_val")
            slice_df = self.db.olap_slice(slice_dim, sel_slice_val)
            st.dataframe(slice_df, use_container_width=True, hide_index=True, height=220)

        st.markdown("---")
        st.markdown("**OLAP Dice (зведена таблиця за поточними фільтрами бічної панелі)**")
        dc1, dc2, dc3 = st.columns(3)
        p_idx = dc1.selectbox(
            "Рядки (Index)", ["Cohort Group", "Occupation", "BMI Category", "Gender"], index=0
        )
        p_col = dc2.selectbox(
            "Стовпці (Columns)", ["Sleep Disorder", "BP Risk Level", "Activity Tier"], index=0
        )
        p_val = dc3.selectbox(
            "Міра (Mean)",
            ["Sleep Duration", "Quality of Sleep", "Stress Level", "Systolic_BP"],
            index=0,
        )
        _, pivot_df = self.db.olap_dice(
            gender=filters["gender"] or None,
            age_range=filters["age_range"],
            occupations=filters["occupations"] or None,
            disorders=filters["disorders"] or None,
            bmi_categories=filters["bmi"] or None,
            pivot_index=p_idx,
            pivot_columns=p_col,
            value_col=p_val,
        )
        if not pivot_df.empty:
            st.dataframe(pivot_df, use_container_width=True)

            st.markdown("**Зведена діаграма OLAP Dice**")
            margin_labels = {"All", "Всього", "Разом", "Total"}
            plot_pivot = pivot_df.copy()
            if len(plot_pivot.index) > 1:
                plot_pivot = plot_pivot.loc[
                    ~plot_pivot.index.astype(str).isin(margin_labels)
                ]
            if len(plot_pivot.columns) > 1:
                plot_pivot = plot_pivot.loc[
                    :, ~plot_pivot.columns.astype(str).isin(margin_labels)
                ]
            plot_pivot = plot_pivot.apply(pd.to_numeric, errors="coerce")

            fig_dice, ax_dice = plt.subplots(1, 2, figsize=(10.5, 3.8))
            palette = ["#111111", "#6E6E6E", "#1F4E79", "#8B1E3F", "#B0B0B0"]

            # Ліва панель: групована діаграма за зведеною таблицею (Index x Columns)
            x_idx = np.arange(len(plot_pivot.index))
            cols = list(plot_pivot.columns)
            bar_w = 0.72 / max(len(cols), 1)
            for i, col_name in enumerate(cols):
                vals = plot_pivot[col_name].values.astype(float)
                offset = (i - (len(cols) - 1) / 2) * bar_w
                bars = ax_dice[0].bar(
                    x_idx + offset,
                    np.nan_to_num(vals, nan=0.0),
                    width=bar_w * 0.92,
                    color=palette[i % len(palette)],
                    edgecolor="#111111",
                    linewidth=0.6,
                    label=str(col_name),
                )
                for bar, raw_v in zip(bars, vals):
                    if np.isfinite(raw_v):
                        ax_dice[0].text(
                            bar.get_x() + bar.get_width() / 2,
                            raw_v,
                            f"{raw_v:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=7.5,
                        )
            valid_left = plot_pivot.values[np.isfinite(plot_pivot.values)]
            if len(valid_left) > 0:
                ax_dice[0].set_ylim(0, float(valid_left.max()) * 1.18)
            ax_dice[0].set_xticks(x_idx)
            ax_dice[0].set_xticklabels([str(x) for x in plot_pivot.index], rotation=15, ha="right")
            ax_dice[0].set_title(f"Зріз OLAP Dice: {p_idx} x {p_col}")
            ax_dice[0].set_ylabel(f"Середнє: {p_val}")
            ax_dice[0].grid(True, axis="y")
            ax_dice[0].legend(fontsize=8, frameon=True)

            # Права панель: підсумок по категоріях стовпця + лінія середнього по зрізу
            grp_df = (
                df_sub.groupby(p_col, as_index=False)[p_val]
                .agg(mean_val="mean", n_cnt="count")
                .sort_values("mean_val", ascending=False)
            )
            overall_mean = float(df_sub[p_val].mean())
            x_lbls = [f"{r[p_col]}\n(N={int(r['n_cnt'])})" for _, r in grp_df.iterrows()]
            bars_r = ax_dice[1].bar(
                x_lbls,
                grp_df["mean_val"].values,
                width=0.52,
                color=[palette[i % len(palette)] for i in range(len(grp_df))],
                edgecolor="#111111",
                linewidth=0.7,
            )
            for bar, v in zip(bars_r, grp_df["mean_val"].values):
                ax_dice[1].text(
                    bar.get_x() + bar.get_width() / 2,
                    v,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax_dice[1].axhline(
                overall_mean,
                color="#8B1E3F",
                ls="--",
                lw=1.5,
                label=f"Середнє по зрізу: {overall_mean:.3f}",
            )
            ax_dice[1].set_ylim(0, max(float(grp_df["mean_val"].max()), overall_mean) * 1.22)
            ax_dice[1].set_title(f"Підсумок за '{p_col}' (N={len(df_sub)})")
            ax_dice[1].set_ylabel(f"Середнє: {p_val}")
            ax_dice[1].grid(True, axis="y")
            ax_dice[1].legend(fontsize=8.5, frameon=True, loc="lower right")

            fig_dice.tight_layout()
            st.pyplot(fig_dice, use_container_width=True)
            plt.close(fig_dice)
        else:
            st.warning("За обраними фільтрами дані відсутні.")

    
    # Вкладка 2: Статистика, регресії (OLS, Poly, Medical, Logit) та Кокс
    
    def _tab_stats(self, df_sub: pd.DataFrame) -> None:
        st.subheader("2. Кореляції, багатофакторна/поліноміальна/логістична регресії та модель Кокса")
        stats_mod = StatsModule(df_sub)

        # 2.1 Кореляції
        st.markdown("**2.1. Кореляційний аналіз (Пірсон та Спірмен)**")
        corr_target = st.selectbox(
            "Цільова змінна для ранжування факторів",
            ["Sleep Duration", "Quality of Sleep"],
            index=0,
            key="corr_target",
        )
        corr_res = stats_mod.compute_correlations(target_col=corr_target)

        col_c1, col_c2 = st.columns([1.05, 1.2])
        with col_c1:
            st.dataframe(
                corr_res["target_summary"].round(4),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Методологічне уточнення: зв'язок тривалості сну з віком (r = +0.34) "
                "і тривалості сну з фізичною активністю (r = +0.21) інтерпретуються окремо в межах когорти 27-59 років."
            )
        with col_c2:
            fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
            short_lbl = [
                c.replace("Physical Activity Level", "Activity")
                .replace("Quality of Sleep", "Quality")
                .replace("Sleep Duration", "Sleep")
                for c in corr_res["pearson_r"].columns
            ]
            p_mat = corr_res["pearson_r"].copy()
            s_mat = corr_res["spearman_rho"].copy()
            p_mat.index = p_mat.columns = short_lbl
            s_mat.index = s_mat.columns = short_lbl

            sns.heatmap(
                p_mat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                ax=axes[0], cbar=False, annot_kws={"size": 7.5}
            )
            axes[0].set_title("Кореляція Пірсона (r)")
            sns.heatmap(
                s_mat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                ax=axes[1], cbar=False, annot_kws={"size": 7.5}
            )
            axes[1].set_title("Рангова кореляція Спірмена (rho)")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("---")

        # 2.2 Багатофакторна лінійна регресія (Enter) + динамічний VIF
        st.markdown(
            "**2.2. Лінійна регресія (метод Enter) та динамічна діагностика мультиколінеарності (VIF / Tolerance)**"
        )
        candidate_x = DEFAULT_OLS_FEATURES + ["BMI_Code", "Diastolic_BP"]
        sel_x = st.multiselect(
            "Оберіть предиктори (за замовчуванням 6 базових факторів; додайте Diastolic_BP для тесту VIF)",
            options=candidate_x,
            default=DEFAULT_OLS_FEATURES,
            format_func=lambda c: f"{FEATURE_LABELS_UA.get(c, c)} [{c}]",
            key="ols_x_select",
        )

        if sel_x:
            try:
                ols_res = stats_mod.fit_linear_regression(x_cols=sel_x, y_col="Sleep Duration")
                s = ols_res["summary"]
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("R^2", f"{s['R2']:.4f}")
                m2.metric("Скориг. R^2", f"{s['Adj_R2']:.4f}")
                m3.metric("RMSE", f"{s['RMSE']:.4f} год")
                m4.metric("Дарбін-Вотсон", f"{s['Durbin_Watson']:.4f}")
                vif_flag = "OK (<5)" if s["Multicollinearity_OK"] else "ВИСОКИЙ (>=5)"
                m5.metric("Max VIF", f"{s['Max_VIF']:.2f} ({vif_flag})")

                st.markdown(
                    f"<div class='formula-box'>{ols_res['equation']}</div>",
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    ols_res["coef_table"][
                        [
                            "Фактор",
                            "B (Нестандарт.)",
                            "Beta (Стандарт.)",
                            "t-статистика",
                            "p-value",
                            "Толерантність",
                            "VIF",
                        ]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True,
                )

                res_df = ols_res["residuals_df"]
                fig_r, ax_r = plt.subplots(1, 2, figsize=(10.5, 3.6))
                ax_r[0].hist(
                    res_df["ZRESID"], bins=15, density=True, color="#D9D9D9", edgecolor="#222222"
                )
                xn = np.linspace(res_df["ZRESID"].min() - 0.5, res_df["ZRESID"].max() + 0.5, 100)
                ax_r[0].plot(xn, stats.norm.pdf(xn, 0, 1), color="#111111", lw=1.8, label="N(0,1)")
                ax_r[0].set_title("Гістограма стандартизованих залишків (*ZRESID)")
                ax_r[0].set_xlabel("*ZRESID")
                ax_r[0].grid(True)
                ax_r[0].legend()

                ax_r[1].scatter(
                    res_df["ZPRED"],
                    res_df["ZRESID"],
                    color="#1F4E79",
                    alpha=0.65,
                    s=26,
                    edgecolors="#111111",
                    linewidths=0.4,
                )
                ax_r[1].axhline(0, color="#111111", lw=1.2, ls="--")
                ax_r[1].axhline(2, color="#888888", lw=0.9, ls=":")
                ax_r[1].axhline(-2, color="#888888", lw=0.9, ls=":")
                ax_r[1].set_title("Діаграма розсіювання: *ZPRED vs *ZRESID")
                ax_r[1].set_xlabel("*ZPRED")
                ax_r[1].set_ylabel("*ZRESID")
                ax_r[1].grid(True)
                fig_r.tight_layout()
                st.pyplot(fig_r, use_container_width=True)
                plt.close(fig_r)
            except ValueError as err:
                st.warning(str(err))
        else:
            st.info("Оберіть щонайменше один фактор для побудови лінійної регресії.")

        st.markdown("---")

        # 2.3 Поліноміальна регресія + Регресія з медичними показниками
        col_p, col_m = st.columns(2)
        with col_p:
            st.markdown("**2.3. Поліноміальна регресія (Stress Level -> Sleep Duration)**")
            poly_deg = st.slider(
                "Степінь полінома (d)", min_value=1, max_value=5, value=3, key="poly_deg"
            )
            poly_res = stats_mod.fit_polynomial_regression(degree=poly_deg)
            st.markdown(
                f"<div class='formula-box'>{poly_res['equation']}</div>",
                unsafe_allow_html=True,
            )

            fig_p, ax_p = plt.subplots(figsize=(5.5, 3.5))
            pts = poly_res["points_df"]
            crv = poly_res["curve_df"]
            ax_p.scatter(pts["x"], pts["y"], color="#8C9BA5", alpha=0.55, s=24, label="Спостереження")
            ax_p.plot(
                crv["x"],
                crv["y_pred"],
                color="#111111",
                lw=2.2,
                label=f"Поліном d={poly_deg} (R^2={poly_res['summary']['R2']:.4f})",
            )
            ax_p.set_title(f"Поліноміальна апроксимація (d={poly_deg})")
            ax_p.set_xlabel("Рівень стресу (балів)")
            ax_p.set_ylabel("Тривалість сну (год)")
            ax_p.grid(True)
            ax_p.legend(frameon=True)
            fig_p.tight_layout()
            st.pyplot(fig_p, use_container_width=True)
            plt.close(fig_p)
            st.dataframe(poly_res["degree_comparison"].round(4), use_container_width=True, hide_index=True)

        with col_m:
            st.markdown("**2.4. Регресія з медичними показниками та Логістична регресія**")
            inc_dia = st.checkbox("Додати Diastolic_BP у медичну регресію (перевірка VIF)", value=False)
            try:
                med_res = stats_mod.fit_medical_regression(include_diastolic=inc_dia)
                st.write(
                    f"Медична OLS (+BMI_Code): **R^2 = {med_res['summary']['R2']:.4f}**, "
                    f"Adj R^2 = {med_res['summary']['Adj_R2']:.4f}, "
                    f"**Max VIF = {med_res['summary']['Max_VIF']:.2f}**"
                )
            except ValueError as err:
                st.warning(str(err))

            st.markdown("**Логістична регресія (прогноз ризику Target = 1)**")
            try:
                logit_res = stats_mod.fit_logistic_regression()
                ls = logit_res["summary"]
                st.write(
                    f"Pseudo R^2 = **{ls['Pseudo_R2']:.4f}** | Accuracy = **{ls['Accuracy']:.4f}** | "
                    f"ROC-AUC = **{ls['ROC_AUC']:.4f}** (подій: {ls['Events_Target_1']}/{ls['N']})"
                )
                st.dataframe(
                    logit_res["coef_table"][
                        ["Фактор", "Коефіцієнт (B)", "Odds Ratio exp(B)", "p-value"]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True,
                )
            except ValueError as err:
                st.warning(str(err))

        st.markdown("---")

        # 2.5 Регресія Кокса
        st.markdown("**2.5. Регресія пропорційних ризиків Кокса (аналіз дожиття, lifelines)**")
        sel_cox = st.multiselect(
            "Коваріати моделі Кокса (час = Age, подія = Target)",
            options=DEFAULT_COX_COVARIATES,
            default=DEFAULT_COX_COVARIATES,
            format_func=lambda c: f"{FEATURE_LABELS_UA.get(c, c)} [{c}]",
            key="cox_covs",
        )
        if sel_cox:
            try:
                cox_res = stats_mod.fit_cox_survival(covariates=sel_cox)
                cs = cox_res["summary"]
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Concordance Index", f"{cs['Concordance']:.4f}")
                k2.metric("Подій (Target=1)", f"{cs['Events']} / {cs['N']}")
                k3.metric("Partial AIC", f"{cs['Partial_AIC']:.2f}")
                k4.metric("LR-тест (p-value)", f"{cs['LR_pvalue']:.2e}")

                st.dataframe(
                    cox_res["coef_table"][
                        [
                            "Коваріата",
                            "log(HR) [coef]",
                            "HR [exp(coef)]",
                            "95% ДІ нижня (log HR)",
                            "95% ДІ верхня (log HR)",
                            "p-value",
                        ]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True,
                )

                fig_c, ax_c = plt.subplots(1, 2, figsize=(10.5, 3.8))
                ct = cox_res["coef_table"]
                y_pos = np.arange(len(ct))
                x_val = ct["log(HR) [coef]"].values
                x_err_l = x_val - ct["95% ДІ нижня (log HR)"].values
                x_err_u = ct["95% ДІ верхня (log HR)"].values - x_val
                ax_c[0].errorbar(
                    x_val,
                    y_pos,
                    xerr=[x_err_l, x_err_u],
                    fmt="o",
                    color="#111111",
                    ecolor="#555555",
                    elinewidth=1.4,
                    capsize=3,
                )
                ax_c[0].axvline(0, color="#8B1E3F", ls="--", lw=1.2)
                ax_c[0].set_yticks(y_pos)
                ax_c[0].set_yticklabels(ct["Код змінної"].values)
                ax_c[0].set_xlabel("log(HR) з 95% ДІ")
                ax_c[0].set_title("Коефіцієнти ризику Кокса (log HR)")
                ax_c[0].grid(True)

                bs = cox_res["baseline_survival"]
                ax_c[1].step(bs["Age"], bs["Baseline_Survival"], where="post", color="#111111", lw=2.0)
                ax_c[1].set_title("Крива базового дожиття (Baseline Survival)")
                ax_c[1].set_xlabel("Вік пацієнта (років)")
                ax_c[1].set_ylabel("Ймовірність без розладу S(t)")
                ax_c[1].set_ylim(-0.02, 1.05)
                ax_c[1].grid(True)

                fig_c.tight_layout()
                st.pyplot(fig_c, use_container_width=True)
                plt.close(fig_c)
            except Exception as err:
                st.warning(f"Модель Кокса недоступна для поточної вибірки: {err}")

    
    # Вкладка 3: Кластеризація, SOM, 6 класифікаторів, Часові ряди, DE/ACO
    
    def _tab_ml_ts(self, df_sub: pd.DataFrame) -> None:
        st.subheader("3. Кластеризація, SOM 5x5, 6 класифікаторів, вікові часові ряди та оптимізація")
        ml = MLModule(df_sub)

        # 3.1 Кластеризація + SOM
        st.markdown("**3.1. Кластеризація (K-means, Agglomerative, GMM) та карта Кохонена (SOM 5x5)**")
        k_val = st.slider("Кількість кластерів K-means (k)", min_value=2, max_value=7, value=3, key="kmeans_k")
        try:
            cl_res = ml.run_clustering(k=k_val)
            c_left, c_right = st.columns([1.15, 1.0])
            with c_left:
                fig_k, ax_k = plt.subplots(1, 2, figsize=(9.2, 3.6))
                elb = cl_res["elbow_df"]
                ax_t = ax_k[0].twinx()
                ax_k[0].plot(elb["k"], elb["Inertia (WCSS)"], "o-", color="#111111", lw=1.8, label="WCSS")
                ax_t.plot(elb["k"], elb["Silhouette"], "s--", color="#8B1E3F", lw=1.6, label="Silhouette")
                ax_k[0].axvline(k_val, color="#777777", ls=":", lw=1.1)
                ax_k[0].set_title("Метод ліктя та Силует")
                ax_k[0].set_xlabel("k")
                ax_k[0].set_ylabel("WCSS")
                ax_t.set_ylabel("Silhouette", color="#8B1E3F")
                ax_k[0].grid(True)

                cdf = cl_res["clustered_df"]
                markers = ["o", "s", "^", "D", "v", "P", "X"]
                colors = ["#111111", "#1F4E79", "#8B1E3F", "#2E6F40", "#7F6000", "#5B2C6F", "#555555"]
                for cid in sorted(cdf["Cluster_KMeans"].unique()):
                    part = cdf[cdf["Cluster_KMeans"] == cid]
                    ax_k[1].scatter(
                        part["Stress Level"],
                        part["Sleep Duration"],
                        s=30,
                        alpha=0.75,
                        marker=markers[cid % len(markers)],
                        color=colors[cid % len(colors)],
                        label=f"C{cid}",
                    )
                ax_k[1].scatter(
                    cl_res["centroids"]["Stress Level"],
                    cl_res["centroids"]["Sleep Duration"],
                    s=140,
                    color="#FFFFFF",
                    edgecolors="#111111",
                    linewidths=1.8,
                    marker="*",
                    zorder=6,
                    label="Центроїди",
                )
                ax_k[1].set_title(f"K-means (k={k_val}, Sil={cl_res['silhouette_kmeans']:.4f})")
                ax_k[1].set_xlabel("Рівень стресу")
                ax_k[1].set_ylabel("Тривалість сну (год)")
                ax_k[1].grid(True)
                ax_k[1].legend(fontsize=7.5, ncol=2)
                fig_k.tight_layout()
                st.pyplot(fig_k, use_container_width=True)
                plt.close(fig_k)

            with c_right:
                st.dataframe(cl_res["comparison_df"].round(4), use_container_width=True, hide_index=True)
                st.markdown("**Крос-таблиця кластерів проти реальних діагнозів:**")
                st.dataframe(cl_res["crosstab"], use_container_width=True)
        except Exception as err:
            st.warning(f"Помилка кластеризації: {err}")

        with st.expander("Показати топологічну карту Кохонена (SOM 5x5)", expanded=False):
            som_res = ml.run_som(grid_h=5, grid_w=5, epochs=100)
            st.write(
                f"Помилка квантування (QE): початкова = **{som_res['qe_initial']:.4f}** -> "
                f"кінцева = **{som_res['qe_final']:.4f}** (100 епох)"
            )
            fig_s, ax_s = plt.subplots(1, 2, figsize=(9.5, 3.6))
            ax_s[0].plot(range(1, som_res["epochs"] + 1), som_res["qe_history"], color="#111111", lw=1.8)
            ax_s[0].set_title("Збіжність навчання SOM 5x5 (QE)")
            ax_s[0].set_xlabel("Епоха")
            ax_s[0].set_ylabel("Помилка квантування (QE)")
            ax_s[0].grid(True)

            sns.heatmap(
                som_res["u_matrix"], annot=True, fmt=".2f", cmap="Greys",
                ax=ax_s[1], linewidths=0.4, linecolor="#CCCCCC"
            )
            ax_s[1].set_title("Топологічна U-матриця SOM 5x5")
            fig_s.tight_layout()
            st.pyplot(fig_s, use_container_width=True)
            plt.close(fig_s)

        st.markdown("---")

        # 3.2 6 класифікаторів
        st.markdown("**3.2. Порівняння 6 алгоритмів класифікації (Train 2/3, Test 1/3, стратифікована CV-5)**")
        try:
            clf_res = ml.train_and_evaluate_classifiers()
            col_ml1, col_ml2 = st.columns([1.3, 1.0])
            with col_ml1:
                st.dataframe(clf_res["metrics_df"].round(4), use_container_width=True, hide_index=True)
                st.caption(
                    f"Лідер за CV-{clf_res['cv_folds']}: {clf_res['best_model_name']} "
                    f"(CV = {clf_res['best_cv_acc']*100:.2f}%, Test = {clf_res['best_test_acc']*100:.2f}%)."
                )
            with col_ml2:
                sel_cm_model = st.selectbox(
                    "Матриця невідповідностей (Test 1/3) для моделі:",
                    options=clf_res["metrics_df"]["Метод класифікації"].tolist(),
                    index=0,
                    key="cm_model_select",
                )
                cm = clf_res["confusion_matrices"][sel_cm_model]
                fig_cm, ax_cm = plt.subplots(figsize=(4.6, 3.4))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Greys",
                    cbar=False,
                    xticklabels=clf_res["classes"],
                    yticklabels=clf_res["classes"],
                    linewidths=0.6,
                    linecolor="#333333",
                    ax=ax_cm,
                )
                ax_cm.set_title(f"Confusion Matrix: {sel_cm_model}")
                ax_cm.set_xlabel("Прогноз")
                ax_cm.set_ylabel("Факт")
                fig_cm.tight_layout()
                st.pyplot(fig_cm, use_container_width=True)
                plt.close(fig_cm)
        except Exception as err:
            st.warning(f"Класифікація недоступна для поточної підмножини: {err}")

        st.markdown("---")

        # 3.3 Вікові часові ряди та SARIMA
        st.markdown("**3.3. Вікові часові ряди (декомпозиція s=4, фільтр 4253H, SARIMA та CCF)**")
        ts_c1, ts_c2 = st.columns(2)
        fc_steps = ts_c1.slider("Горизонт прогнозу SARIMA (кроків уперед)", 1, 15, 10, key="sarima_steps")
        ses_alpha = ts_c2.slider("Параметр згладжування SES (alpha)", 0.10, 0.80, 0.35, 0.05, key="ses_alpha")

        try:
            ts_res = ml.analyze_time_series(
                forecast_steps=fc_steps, seasonal_period=4, ses_alpha=ses_alpha
            )
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Періодів (T)", f"{ts_res['n_periods']}")
            t2.metric("Лінійний тренд R^2", f"{ts_res['trend_summary']['R2']:.4f}")
            t3.metric("SARIMA AIC", f"{ts_res['sarima_aic']:.2f}")
            t4.metric("ADF p-value", f"{ts_res['trend_summary']['adf_pvalue']:.4f}")

            sdf = ts_res["series_df"]
            fc_df = ts_res["forecast_df"]

            fig_ts, ax_ts = plt.subplots(1, 2, figsize=(10.5, 3.8))
            ax_ts[0].plot(sdf["t"], sdf["Observed"], "o:", color="#888888", ms=4, label="Вихідний ряд")
            ax_ts[0].plot(sdf["t"], sdf["Filter_4253H"], "-", color="#111111", lw=2.2, label="Фільтр 4253H")
            ax_ts[0].plot(sdf["t"], sdf["SMA_4"], "--", color="#1F4E79", lw=1.4, label="SMA-4")
            ax_ts[0].plot(sdf["t"], sdf["SES"], "-.", color="#8B1E3F", lw=1.4, label=f"SES ({ses_alpha:.2f})")
            ax_ts[0].set_title("Згладжування та фільтрація вікового ряду")
            ax_ts[0].set_xlabel("Період t")
            ax_ts[0].set_ylabel("Середній сон (год)")
            ax_ts[0].grid(True)
            ax_ts[0].legend(fontsize=8)

            last_t = int(sdf["t"].iloc[-1])
            last_y = float(sdf["Observed"].iloc[-1])
            ax_ts[1].plot(sdf["t"], sdf["Observed"], color="#111111", lw=1.6, label=f"Факт (1..{last_t})")
            ax_ts[1].plot(
                np.insert(fc_df["Період (t)"].values, 0, last_t),
                np.insert(fc_df["Прогноз (год)"].values, 0, last_y),
                "o--",
                color="#8B1E3F",
                lw=1.8,
                ms=4,
                label=f"Прогноз ({fc_steps} кр.)",
            )
            ax_ts[1].fill_between(
                fc_df["Період (t)"],
                fc_df["Нижня межа 90% ДІ"],
                fc_df["Верхня межа 90% ДІ"],
                color="#CCCCCC",
                alpha=0.45,
                label="90% ДІ",
            )
            ax_ts[1].set_title(f"{ts_res['used_forecast_model']} та прогноз")
            ax_ts[1].set_xlabel("Період t")
            ax_ts[1].set_ylabel("Тривалість сну (год)")
            ax_ts[1].grid(True)
            ax_ts[1].legend(fontsize=8)
            fig_ts.tight_layout()
            st.pyplot(fig_ts, use_container_width=True)
            plt.close(fig_ts)

            tb1, tb2 = st.columns(2)
            with tb1:
                st.markdown("**Порівняння ARIMA/SARIMA (Бокс-Дженкінс)**")
                st.dataframe(ts_res["arima_table"].round(4), use_container_width=True, hide_index=True)
                st.markdown("**Порівняння згладжування та фільтрації**")
                st.dataframe(ts_res["smoothing_df"].round(4), use_container_width=True, hide_index=True)
            with tb2:
                st.markdown(f"**Таблиця прогнозу на {fc_steps} періодів (90% ДІ)**")
                st.dataframe(fc_df.round(4), use_container_width=True, hide_index=True)
                st.markdown("**Взаємна кореляція (CCF, лаги 0..5)**")
                st.dataframe(ts_res["ccf_df"].round(4), use_container_width=True, hide_index=True)
        except Exception as err:
            st.warning(f"Аналіз часових рядів недоступний для поточної вибірки: {err}")

        # 3.4 Оптимізація DE та маршрутизація ACO
        with st.expander("3.4. Еволюційна оптимізація порогу (DE) та мурашиний алгоритм (ACO)", expanded=False):
            col_opt1, col_opt2 = st.columns(2)
            with col_opt1:
                st.markdown("**Диференціальна еволюція (DE): оптимізація порогу ризику**")
                try:
                    de_res = ml.optimize_risk_threshold_de()
                    st.write(
                        f"Базовий поріг `0.50`: F1 = **{de_res['baseline_f1']:.4f}**, "
                        f"Acc = **{de_res['baseline_acc']:.4f}**"
                    )
                    st.write(
                        f"Оптимальний DE поріг `{de_res['optimal_threshold']:.4f}`: "
                        f"F1 = **{de_res['optimal_f1']:.4f}**, Acc = **{de_res['optimal_acc']:.4f}**"
                    )
                except Exception as err:
                    st.warning(str(err))

            with col_opt2:
                st.markdown("**Мурашиний алгоритм (ACO): маршрут обходу 8 профілів пацієнтів**")
                try:
                    aco_res = ml.run_aco_routing(n_nodes=8, n_ants=20, n_iter=50)
                    st.write(
                        f"Оптимальний цикл: `{' -> '.join(map(str, aco_res['best_tour_closed']))}` | "
                        f"**L_min = {aco_res['best_length']:.4f}**"
                    )
                    fig_a, ax_a = plt.subplots(figsize=(5.0, 3.2))
                    tc = aco_res["cities_orig"][aco_res["best_tour_closed"]]
                    ax_a.plot(tc[:, 0], tc[:, 1], "o-", color="#111111", lw=1.7)
                    for i, (cx, cy) in enumerate(aco_res["cities_orig"]):
                        ax_a.annotate(
                            f"V{i}", (cx, cy), xytext=(4, 4), textcoords="offset points", fontsize=8
                        )
                    ax_a.set_title("Маршрут ACO (Вік vs Систолічний АТ)")
                    ax_a.set_xlabel("Середній вік (років)")
                    ax_a.set_ylabel("Середній Systolic_BP")
                    ax_a.grid(True)
                    fig_a.tight_layout()
                    st.pyplot(fig_a, use_container_width=True)
                    plt.close(fig_a)
                except Exception as err:
                    st.warning(str(err))

    
    # Вкладка 4: Нечітка логіка (Мамдані vs Сугено)
    
    def _tab_fuzzy(self, df_sub: pd.DataFrame) -> None:
        st.subheader("4. Нечітке логічне виведення: рушій Мамдані (gaussmf) проти Сугено (1-го порядку)")

        eval_res = self.fuzzy.evaluate_dataset(df_sub)
        f1, f2, f3 = st.columns(3)
        f1.metric("Мамдані (gaussmf, 9 правил) R^2", f"{eval_res['mamdani_r2']:.4f}")
        f2.metric("Сугено (1-й порядок, 9 правил) R^2", f"{eval_res['sugeno_r2']:.4f}")
        f3.metric("Вибірка верифікації (N)", f"{len(eval_res['predictions_df'])}")

        st.dataframe(eval_res["metrics_df"].round(4), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("**Інтерактивний Rule Viewer (живе порівняння Мамдані та Сугено в точці [Сон, Стрес])**")
        rc1, rc2 = st.columns(2)
        rv_dur = rc1.slider("Тривалість сну x1 (год)", 5.0, 9.0, 6.5, 0.1, key="rv_dur")
        rv_str = rc2.slider("Рівень стресу x2 (балів)", 1.0, 10.0, 7.0, 0.5, key="rv_str")

        mam_d = self.fuzzy.evaluate_mamdani(rv_dur, rv_str, return_details=True)
        sug_d = self.fuzzy.evaluate_sugeno(rv_dur, rv_str, return_details=True)

        fig_rv, ax_rv = plt.subplots(1, 2, figsize=(10.5, 3.8))
        for mf_vals in mam_d["out_mfs"].values():
            ax_rv[0].plot(mam_d["y_grid"], mf_vals, "--", color="#999999", lw=1.0)
        ax_rv[0].fill_between(
            mam_d["y_grid"], 0, mam_d["aggregated_mf"], color="#CCCCCC", alpha=0.8, label="Агрегована множина"
        )
        ax_rv[0].axvline(mam_d["score"], color="#111111", lw=2.2, label=f"Центроїд = {mam_d['score']:.2f}")
        ax_rv[0].set_title(f"Мамдані (gaussmf): [{rv_dur:.1f}; {rv_str:.1f}]")
        ax_rv[0].set_xlabel("Quality of Sleep (балів)")
        ax_rv[0].set_ylabel("Ступінь належності")
        ax_rv[0].grid(True)
        ax_rv[0].legend(fontsize=8.5)

        alphas = sug_d["alphas"]
        z_stars = sug_d["z_stars"]
        active = np.where(alphas > 0)[0]
        if len(active) > 0:
            _, stemlines, _ = ax_rv[1].stem(
                z_stars[active], alphas[active], linefmt="#444444", markerfmt="ko", basefmt="k-"
            )
            plt.setp(stemlines, linewidth=1.4)
            for idx_r in active:
                ax_rv[1].annotate(
                    f"R{idx_r+1}: {z_stars[idx_r]:.2f}",
                    (z_stars[idx_r], alphas[idx_r]),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax_rv[1].axvline(
            sug_d["score"], color="#8B1E3F", lw=2.2, ls="--", label=f"Зваж. середнє = {sug_d['score']:.2f}"
        )
        ax_rv[1].set_xlim(4.0, 10.0)
        ax_rv[1].set_ylim(0, max(float(alphas.max()) * 1.35, 0.5))
        ax_rv[1].set_title(f"Сугено (1-й порядок): [{rv_dur:.1f}; {rv_str:.1f}]")
        ax_rv[1].set_xlabel("Виходи активних правил z*_i")
        ax_rv[1].set_ylabel("Рівень відтинання alpha_i")
        ax_rv[1].grid(True)
        ax_rv[1].legend(fontsize=8.5)
        fig_rv.tight_layout()
        st.pyplot(fig_rv, use_container_width=True)
        plt.close(fig_rv)

        st.markdown("**Поверхні відгуку (Surface Viewer): Мамдані vs Сугено**")
        surf = self.fuzzy.build_response_surfaces(grid_n=24)
        fig_sf = plt.figure(figsize=(10.5, 4.2))

        ax_s1 = fig_sf.add_subplot(1, 2, 1, projection="3d")
        ax_s1.plot_surface(
            surf["D_mesh"], surf["S_mesh"], surf["Z_mamdani"],
            cmap="Greys", edgecolor="#333333", linewidth=0.25, alpha=0.72
        )
        ax_s1.scatter(
            [rv_dur], [rv_str], [mam_d["score"]],
            color="#B00020", edgecolors="#111111", s=65, depthshade=False, zorder=10,
            label=f"Точка [{rv_dur:.1f}; {rv_str:.1f}] -> {mam_d['score']:.2f}"
        )
        ax_s1.plot(
            [rv_dur, rv_dur], [rv_str, rv_str], [4.0, mam_d["score"]],
            color="#B00020", ls="--", lw=1.5
        )
        ax_s1.set_title("Поверхня відгуку: Мамдані (gaussmf)")
        ax_s1.set_xlabel("Сон (год)")
        ax_s1.set_ylabel("Стрес")
        ax_s1.set_zlabel("Якість сну")
        ax_s1.legend(loc="upper left", fontsize=8)

        ax_s2 = fig_sf.add_subplot(1, 2, 2, projection="3d")
        ax_s2.plot_surface(
            surf["D_mesh"], surf["S_mesh"], surf["Z_sugeno"],
            cmap="Blues", edgecolor="#333333", linewidth=0.25, alpha=0.72
        )
        ax_s2.scatter(
            [rv_dur], [rv_str], [sug_d["score"]],
            color="#B00020", edgecolors="#111111", s=65, depthshade=False, zorder=10,
            label=f"Точка [{rv_dur:.1f}; {rv_str:.1f}] -> {sug_d['score']:.2f}"
        )
        ax_s2.plot(
            [rv_dur, rv_dur], [rv_str, rv_str], [4.0, sug_d["score"]],
            color="#B00020", ls="--", lw=1.5
        )
        ax_s2.set_title("Поверхня відгуку: Сугено (1-й порядок)")
        ax_s2.set_xlabel("Сон (год)")
        ax_s2.set_ylabel("Стрес")
        ax_s2.set_zlabel("Якість сну")
        ax_s2.legend(loc="upper left", fontsize=8)

        fig_sf.tight_layout()
        st.pyplot(fig_sf, use_container_width=True)
        plt.close(fig_sf)

    
    # Вкладка 5: Калькулятор пацієнта, донавчання ML та Model_Audit_Log
    
    def _tab_calculator(self, df_all: pd.DataFrame) -> None:
        st.subheader("5. Калькулятор профілю пацієнта, рекомендації, донавчання та журнал аудиту")

        ml = MLModule(df_all)
        clf_eval = ml.train_and_evaluate_classifiers()

        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            p_gender = st.selectbox("Стать", ["Male", "Female"], index=0, key="p_gender")
            p_age = st.number_input("Вік (років)", min_value=18, max_value=85, value=44, step=1, key="p_age")
            occ_list = sorted(df_all["Occupation"].dropna().unique().tolist())
            default_occ_idx = occ_list.index("Engineer") if "Engineer" in occ_list else 0
            p_occ = st.selectbox("Професія", occ_list, index=default_occ_idx, key="p_occ")
            p_bmi = st.selectbox("Категорія ІМТ", ["Normal", "Overweight", "Obese"], index=1, key="p_bmi")

        with col_in2:
            p_sleep = st.slider("Тривалість сну (год)", 4.5, 9.5, 6.2, 0.1, key="p_sleep")
            p_qual = st.slider("Суб'єктивна якість сну (1-10)", 3, 10, 6, 1, key="p_qual")
            p_stress = st.slider("Рівень стресу (1-10)", 1, 10, 8, 1, key="p_stress")
            p_act = st.slider("Фізична активність (хв/добу)", 15, 120, 40, 5, key="p_act")

        with col_in3:
            p_sys = st.number_input("Систолічний АТ (мм рт. ст.)", min_value=95, max_value=190, value=136, step=1, key="p_sys")
            p_dia = st.number_input("Діастолічний АТ (мм рт. ст.)", min_value=60, max_value=120, value=88, step=1, key="p_dia")
            p_hr = st.number_input("ЧСС у спокої (уд/хв)", min_value=45, max_value=130, value=82, step=1, key="p_hr")
            p_steps = st.number_input("Кроки за добу", min_value=1000, max_value=20000, value=4500, step=500, key="p_steps")

        sel_model = st.selectbox(
            "Класифікатор для оцінки ризику та донавчання",
            options=clf_eval["metrics_df"]["Метод класифікації"].tolist(),
            index=0,
            key="calc_ml_model",
        )

        patient_profile = {
            "Age": float(p_age),
            "Sleep Duration": float(p_sleep),
            "Quality of Sleep": float(p_qual),
            "Physical Activity Level": float(p_act),
            "Stress Level": float(p_stress),
            "Heart Rate": float(p_hr),
            "Daily Steps": float(p_steps),
            "Systolic_BP": float(p_sys),
            "Diastolic_BP": float(p_dia),
            "BMI Category": p_bmi,
        }

        ml_pred = ml.predict_patient(patient_profile, model_name=sel_model)
        adv_res = self.fuzzy.analyze_patient_profile(patient_profile, ml_prediction=ml_pred)

        st.markdown("---")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Оцінка Мамдані (gaussmf)", f"{adv_res['mamdani_score']:.2f} / 10")
        r2.metric("Оцінка Сугено (1-й пор.)", f"{adv_res['sugeno_score']:.2f} / 10")
        r3.metric("Прогноз ML-класу", ml_pred["predicted_class"])
        r4.metric("Ймовірність ризику P(Target=1)", f"{ml_pred['risk_probability'] * 100:.1f}%")

        probs_str = " | ".join(
            [f"{cls}: {prob * 100:.1f}%" for cls, prob in ml_pred["class_probabilities"].items()]
        )
        st.caption(
            f"Категорія нечіткої оцінки: {adv_res['quality_band']} | "
            f"Розподіл ймовірностей ({sel_model}): {probs_str}"
        )

        col_dev, col_rec = st.columns([1.15, 1.0])
        with col_dev:
            st.markdown("**Детектор відхилень від клінічної норми**")
            st.dataframe(adv_res["deviations_df"], use_container_width=True, hide_index=True)

        with col_rec:
            st.markdown("**Персоналізовані прикладні рекомендації**")
            rec_df = pd.DataFrame(adv_res["recommendations"])
            st.dataframe(rec_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("**Збереження нового пацієнта в SQLite та живе донавчання класифікатора**")
        sv1, sv2 = st.columns([1.0, 1.2])
        save_label = sv1.selectbox(
            "Діагноз для фіксації в БД (підтверджений або прогноз ML)",
            options=["None", "Insomnia", "Sleep Apnea"],
            index=["None", "Insomnia", "Sleep Apnea"].index(ml_pred["predicted_class"]),
            key="save_disorder_label",
        )
        if sv2.button("Зберегти запис у БД та донавчити класифікатор", type="primary", use_container_width=True):
            new_fact_id = self.db.add_patient_record(
                gender=p_gender,
                age=int(p_age),
                occupation=p_occ,
                sleep_duration=float(p_sleep),
                quality_of_sleep=int(p_qual),
                physical_activity_level=int(p_act),
                stress_level=int(p_stress),
                bmi_category=p_bmi,
                systolic_bp=float(p_sys),
                diastolic_bp=float(p_dia),
                heart_rate=int(p_hr),
                daily_steps=int(p_steps),
                sleep_disorder=save_label,
                fuzzy_mamdani_score=round(adv_res["mamdani_score"], 4),
                fuzzy_sugeno_score=round(adv_res["sugeno_score"], 4),
                predicted_risk_prob=round(ml_pred["risk_probability"], 4),
            )
            retrain_res = ml.retrain_after_insert(
                db=self.db, fact_id=new_fact_id, model_name=sel_model
            )
            st.session_state["db_version"] += 1
            st.session_state["last_retrain_info"] = {
                "fact_id": new_fact_id,
                "n_samples": retrain_res["n_samples"],
                "run_id": retrain_res["audit_run_id"],
                "model": retrain_res["retrained_model"],
                "cv_acc": retrain_res["best_cv_acc"],
                "test_acc": retrain_res["best_test_acc"],
            }
            st.rerun()

        if st.session_state["last_retrain_info"]:
            info = st.session_state["last_retrain_info"]
            st.success(
                f"Збережено запис fact_id = {info['fact_id']} (новий обсяг БД: N = {info['n_samples']}). "
                f"Модель '{info['model']}' донавчено (run_id = {info['run_id']}, "
                f"краща CV-5 = {info['cv_acc']*100:.2f}%, Test = {info['test_acc']*100:.2f}%)."
            )

        st.markdown("**Журнал аудиту моделей (`Model_Audit_Log`, SQLite)**")
        audit_df = self.db.get_audit_log(limit=20)
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

    
    # Головний метод запуску інтерфейсу
    
    def run(self) -> None:
        st.set_page_config(
            page_title="Sleep Health Data Mining - ІАД РГР",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

        st.markdown(
            "### Аналіз впливу способу життя людини на здоров'я сну засобами ІАД"
        )
        st.caption(
            "МНТУ ім. акад. Юрія Бугая | Кафедра ІКНТ | гр. І-32, Черемисов І.В. | "
            "SQLite Star Schema + OLAP + Статистика + Кокс + ML/SARIMA + Мамдані/Сугено"
        )

        df_all = self._load_full_df()
        df_sub, filters = self._render_sidebar(df_all)

        if df_sub.empty:
            st.error("Обрані фільтри повернули порожню вибірку (N = 0). Розширте умови у бічній панелі.")
            return

        tabs = st.tabs(
            [
                "1. БД та OLAP-куб",
                "2. Статистика, регресії, Кокс",
                "3. Кластери, ML та часові ряди",
                "4. Нечітка логіка (Мамдані / Сугено)",
                "5. Калькулятор пацієнта та аудит",
            ]
        )

        with tabs[0]:
            self._tab_olap(df_all, df_sub, filters)
        with tabs[1]:
            self._tab_stats(df_sub)
        with tabs[2]:
            self._tab_ml_ts(df_sub)
        with tabs[3]:
            self._tab_fuzzy(df_sub)
        with tabs[4]:
            self._tab_calculator(df_all)

if __name__ == "__main__":
    dashboard = WebDashboard()
    dashboard.run()