"""
stats_survival.py - Модуль кореляційного, регресійного аналізу та регресії Кокса для РГР
«Аналіз впливу способу життя людини на загальний стан здоров'я сну засобами інтелектуального аналізу даних».
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

try:
    from lifelines import CoxPHFitter
except ImportError:
    CoxPHFitter = None


FEATURE_LABELS_UA: Dict[str, str] = {
    "const": "Вільний член (Константа)",
    "Age": "Вік пацієнта (років)",
    "Sleep Duration": "Тривалість сну (год)",
    "Quality of Sleep": "Якість сну (балів, 1-10)",
    "Physical Activity Level": "Рівень фізичної активності (хв/добу)",
    "Stress Level": "Рівень стресу (балів, 1-10)",
    "Heart Rate": "Частота серцевих скорочень (уд/хв)",
    "Daily Steps": "Кількість кроків за добу",
    "Systolic_BP": "Систолічний артеріальний тиск (мм рт. ст.)",
    "Diastolic_BP": "Діастолічний артеріальний тиск (мм рт. ст.)",
    "BMI_Code": "Категорія ІМТ (0-Норма, 1-Надлишок, 2-Ожиріння)",
    "Target": "Наявність розладу сну (0/1)",
}

DEFAULT_OLS_FEATURES: List[str] = [
    "Age",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic_BP",
]

DEFAULT_MEDICAL_FEATURES: List[str] = [
    "Age",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic_BP",
    "BMI_Code",
]

DEFAULT_LOGIT_FEATURES: List[str] = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic_BP",
    "BMI_Code",
]

DEFAULT_COX_COVARIATES: List[str] = [
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic_BP",
]


class StatsModule:
    """Статистичний аналіз: кореляції, лінійна/медична/поліноміальна/логістична регресії та модель Кокса."""

    def __init__(self, df: Optional[pd.DataFrame] = None) -> None:
        self.df = self._prepare_df(df) if df is not None else None

    @staticmethod
    def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "BMI_Code" not in out.columns and "BMI Category" in out.columns:
            bmi_map = {"Normal": 0, "Normal Weight": 0, "Overweight": 1, "Obese": 2}
            out["BMI_Code"] = out["BMI Category"].map(bmi_map).fillna(0).astype(float)
        if "Target" not in out.columns and "Sleep Disorder" in out.columns:
            out["Target"] = (
                out["Sleep Disorder"].fillna("None").apply(lambda x: 0 if x == "None" else 1)
            )
        return out

    @staticmethod
    def label_ua(col_name: str) -> str:
        return FEATURE_LABELS_UA.get(col_name, col_name)

    def _resolve_df(self, df: Optional[pd.DataFrame]) -> pd.DataFrame:
        if df is not None:
            return self._prepare_df(df)
        if self.df is not None:
            return self.df
        raise ValueError("Не передано DataFrame для статистичного аналізу.")

    
    # 1. Кореляційний аналіз (Пірсон та Спірмен)
    
    def compute_correlations(
        self,
        df: Optional[pd.DataFrame] = None,
        columns: Optional[List[str]] = None,
        target_col: str = "Sleep Duration",
    ) -> Dict[str, pd.DataFrame]:
        data_full = self._resolve_df(df)
        if columns is None:
            columns = [
                "Sleep Duration",
                "Quality of Sleep",
                "Stress Level",
                "Age",
                "Physical Activity Level",
                "Heart Rate",
                "Daily Steps",
                "Systolic_BP",
            ]
        cols = [c for c in columns if c in data_full.columns]
        data = data_full[cols].dropna()

        pearson_r = pd.DataFrame(index=cols, columns=cols, dtype=float)
        pearson_p = pd.DataFrame(index=cols, columns=cols, dtype=float)
        spearman_rho = pd.DataFrame(index=cols, columns=cols, dtype=float)
        spearman_p = pd.DataFrame(index=cols, columns=cols, dtype=float)

        for r_col in cols:
            for c_col in cols:
                if data[r_col].nunique() < 2 or data[c_col].nunique() < 2:
                    pearson_r.loc[r_col, c_col] = np.nan
                    pearson_p.loc[r_col, c_col] = np.nan
                    spearman_rho.loc[r_col, c_col] = np.nan
                    spearman_p.loc[r_col, c_col] = np.nan
                else:
                    r_val, p_val = stats.pearsonr(data[r_col], data[c_col])
                    rho_val, sp_val = stats.spearmanr(data[r_col], data[c_col])
                    pearson_r.loc[r_col, c_col] = r_val
                    pearson_p.loc[r_col, c_col] = p_val
                    spearman_rho.loc[r_col, c_col] = rho_val
                    spearman_p.loc[r_col, c_col] = sp_val

        target_rows = []
        if target_col in cols:
            for c_col in cols:
                if c_col == target_col:
                    continue
                target_rows.append(
                    {
                        "Фактор": self.label_ua(c_col),
                        "Код змінної": c_col,
                        "Пірсон (r)": pearson_r.loc[target_col, c_col],
                        "p-value (Пірсон)": pearson_p.loc[target_col, c_col],
                        "Спірмен (rho)": spearman_rho.loc[target_col, c_col],
                        "p-value (Спірмен)": spearman_p.loc[target_col, c_col],
                    }
                )
        target_summary = pd.DataFrame(target_rows)
        if not target_summary.empty:
            target_summary = target_summary.reindex(
                target_summary["Пірсон (r)"].abs().sort_values(ascending=False).index
            ).reset_index(drop=True)

        return {
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_rho": spearman_rho,
            "spearman_p": spearman_p,
            "target_summary": target_summary,
        }

    
    # 2. Багатофакторна лінійна регресія (метод Enter) + динамічний VIF
    
    def fit_linear_regression(
        self,
        df: Optional[pd.DataFrame] = None,
        x_cols: Optional[List[str]] = None,
        y_col: str = "Sleep Duration",
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        selected_x = list(DEFAULT_OLS_FEATURES) if not x_cols else list(x_cols)
        selected_x = [c for c in selected_x if c in data_full.columns and c != y_col]
        if not selected_x:
            raise ValueError("Оберіть хоча б один фактор для лінійної регресії.")

        data = data_full[[y_col] + selected_x].dropna()
        active_x = [c for c in selected_x if data[c].nunique() > 1]
        if not active_x:
            raise ValueError("Після фільтрації усі вибрані фактори мають константні значення.")
        if len(data) <= len(active_x) + 2:
            raise ValueError("Недостатньо спостережень у відфільтрованій вибірці для побудови OLS.")

        X = data[active_x].astype(float)
        y = data[y_col].astype(float)
        X_const = sm.add_constant(X, has_constant="add")
        model = sm.OLS(y, X_const).fit()

        std_y = y.std(ddof=1)
        std_x = X.std(ddof=1)
        betas = [np.nan] + [
            float(model.params[col] * (std_x[col] / std_y)) if std_y > 0 else np.nan
            for col in active_x
        ]

        if len(active_x) == 1:
            vifs = [np.nan, 1.0]
        else:
            vifs = [np.nan] + [
                float(variance_inflation_factor(X_const.values, i))
                for i in range(1, X_const.shape[1])
            ]
        tolerances = [np.nan] + [
            (1.0 / v if (np.isfinite(v) and v > 0) else np.nan) for v in vifs[1:]
        ]

        dw_stat = float(durbin_watson(model.resid))
        coef_table = pd.DataFrame(
            {
                "Фактор": [self.label_ua(idx) for idx in model.params.index],
                "Код змінної": list(model.params.index),
                "B (Нестандарт.)": model.params.values,
                "Стд. помилка": model.bse.values,
                "Beta (Стандарт.)": betas,
                "t-статистика": model.tvalues.values,
                "p-value": model.pvalues.values,
                "Толерантність": tolerances,
                "VIF": vifs,
            }
        )

        valid_vifs = [v for v in vifs[1:] if np.isfinite(v)]
        max_vif = float(max(valid_vifs)) if valid_vifs else 1.0

        summary = {
            "N": int(len(data)),
            "R": float(np.sqrt(max(model.rsquared, 0.0))),
            "R2": float(model.rsquared),
            "Adj_R2": float(model.rsquared_adj),
            "RMSE": float(np.sqrt(model.mse_resid)),
            "F_stat": float(model.fvalue) if model.fvalue is not None else np.nan,
            "F_pvalue": float(model.f_pvalue) if model.f_pvalue is not None else np.nan,
            "Durbin_Watson": dw_stat,
            "Max_VIF": max_vif,
            "Multicollinearity_OK": bool(max_vif < 5.0),
        }

        eq_parts = [f"{y_col} = {model.params['const']:.4f}"]
        for col in active_x:
            val = model.params[col]
            sign = "+" if val >= 0 else "-"
            eq_parts.append(f"{sign} {abs(val):.4f} * {col}")
        equation = " ".join(eq_parts)

        pred = model.fittedvalues
        resid = model.resid
        se_est = float(np.sqrt(model.mse_resid))
        std_pred = (pred - pred.mean()) / (pred.std(ddof=1) if pred.std(ddof=1) > 0 else 1.0)
        std_resid = resid / (se_est if se_est > 0 else 1.0)

        residuals_df = pd.DataFrame(
            {
                "Observed": y.values,
                "Predicted": pred.values,
                "Residual": resid.values,
                "ZPRED": std_pred.values,
                "ZRESID": std_resid.values,
            }
        )

        return {
            "model": model,
            "summary": summary,
            "coef_table": coef_table,
            "equation": equation,
            "residuals_df": residuals_df,
            "active_features": active_x,
        }

    
    # 3. Регресія з медичними показниками (тиск, ЧСС, ІМТ)
    
    def fit_medical_regression(
        self,
        df: Optional[pd.DataFrame] = None,
        y_col: str = "Sleep Duration",
        include_diastolic: bool = False,
        clinical_only: bool = False,
    ) -> Dict[str, Any]:
        if clinical_only:
            cols = ["Systolic_BP", "Heart Rate", "BMI_Code"]
            if include_diastolic:
                cols.insert(1, "Diastolic_BP")
        else:
            cols = list(DEFAULT_MEDICAL_FEATURES)
            if include_diastolic:
                cols.append("Diastolic_BP")
        return self.fit_linear_regression(df=df, x_cols=cols, y_col=y_col)

    
    # 4. Поліноміальна регресія (Stress Level -> Sleep Duration, степінь d)
    
    def fit_polynomial_regression(
        self,
        df: Optional[pd.DataFrame] = None,
        x_col: str = "Stress Level",
        y_col: str = "Sleep Duration",
        degree: int = 3,
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        data = data_full[[x_col, y_col]].dropna()
        x = data[x_col].astype(float).values
        y = data[y_col].astype(float).values

        degree = int(max(1, min(degree, 5)))
        X_poly = np.column_stack([np.ones(len(x))] + [x ** p for p in range(1, degree + 1)])
        model = sm.OLS(y, X_poly).fit()

        coef_table = pd.DataFrame(
            {
                "Компонента": ["Константа (b0)"]
                + [f"({self.label_ua(x_col)})^{p}" for p in range(1, degree + 1)],
                "Степінь": list(range(0, degree + 1)),
                "Коефіцієнт": model.params,
                "Стд. помилка": model.bse,
                "t-статистика": model.tvalues,
                "p-value": model.pvalues,
            }
        )

        deg_rows = []
        for d in range(1, 5):
            Xd = np.column_stack([np.ones(len(x))] + [x ** p for p in range(1, d + 1)])
            md = sm.OLS(y, Xd).fit()
            deg_rows.append(
                {
                    "Степінь полінома (d)": d,
                    "R^2": float(md.rsquared),
                    "Скоригований R^2": float(md.rsquared_adj),
                    "RMSE": float(np.sqrt(md.mse_resid)),
                    "AIC": float(md.aic),
                }
            )
        degree_comparison = pd.DataFrame(deg_rows)

        x_grid = np.linspace(float(x.min()), float(x.max()), 120)
        X_grid = np.column_stack([np.ones(len(x_grid))] + [x_grid ** p for p in range(1, degree + 1)])
        y_grid = model.predict(X_grid)

        eq_terms = [f"{model.params[0]:.4f}"]
        for p in range(1, degree + 1):
            val = model.params[p]
            sign = "+" if val >= 0 else "-"
            var_part = "x" if p == 1 else f"x^{p}"
            eq_terms.append(f"{sign} {abs(val):.4f}*{var_part}")
        equation = f"{y_col} = " + " ".join(eq_terms)

        return {
            "model": model,
            "degree": degree,
            "summary": {
                "N": int(len(data)),
                "Degree": degree,
                "R2": float(model.rsquared),
                "Adj_R2": float(model.rsquared_adj),
                "RMSE": float(np.sqrt(model.mse_resid)),
                "F_stat": float(model.fvalue),
                "F_pvalue": float(model.f_pvalue),
                "AIC": float(model.aic),
            },
            "coef_table": coef_table,
            "degree_comparison": degree_comparison,
            "equation": equation,
            "curve_df": pd.DataFrame({"x": x_grid, "y_pred": y_grid}),
            "points_df": pd.DataFrame({"x": x, "y": y}),
        }

    
    # 5. Логістична регресія (бінарний ризик розладу сну Target = 0/1)
    
    def fit_logistic_regression(
        self,
        df: Optional[pd.DataFrame] = None,
        x_cols: Optional[List[str]] = None,
        target_col: str = "Target",
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        selected_x = list(DEFAULT_LOGIT_FEATURES) if not x_cols else list(x_cols)
        selected_x = [c for c in selected_x if c in data_full.columns and c != target_col]
        data = data_full[[target_col] + selected_x].dropna()

        if data[target_col].nunique() < 2:
            raise ValueError(
                "У вибраній підмножині присутній лише один клас Target; логістична регресія неможлива."
            )

        active_x = [c for c in selected_x if data[c].nunique() > 1]
        X = sm.add_constant(data[active_x].astype(float), has_constant="add")
        y = data[target_col].astype(int)

        method_used = "MLE (Logit)"
        try:
            model = sm.Logit(y, X).fit(disp=False, maxiter=200)
        except Exception:
            method_used = "Regularized Logit (alpha=0.1)"
            model = sm.Logit(y, X).fit_regularized(method="l1", alpha=0.1, disp=False)

        probs = np.clip(model.predict(X), 1e-6, 1.0 - 1e-6)
        preds = (probs >= 0.5).astype(int)
        acc = float(accuracy_score(y, preds))
        auc = float(roc_auc_score(y, probs))
        cm = confusion_matrix(y, preds)

        odds_ratios = np.exp(np.clip(model.params.values, -20, 20))
        coef_table = pd.DataFrame(
            {
                "Фактор": [self.label_ua(idx) for idx in model.params.index],
                "Код змінної": list(model.params.index),
                "Коефіцієнт (B)": model.params.values,
                "Odds Ratio exp(B)": odds_ratios,
                "Стд. помилка": model.bse.values if hasattr(model, "bse") else np.nan,
                "p-value": model.pvalues.values if hasattr(model, "pvalues") else np.nan,
            }
        )

        pseudo_r2 = float(model.prsquared) if hasattr(model, "prsquared") else np.nan
        return {
            "model": model,
            "method": method_used,
            "summary": {
                "N": int(len(data)),
                "Events_Target_1": int(y.sum()),
                "Pseudo_R2": pseudo_r2,
                "Accuracy": acc,
                "ROC_AUC": auc,
            },
            "coef_table": coef_table,
            "confusion_matrix": cm,
            "probabilities": probs.values,
        }

    
    # 6. Регресія пропорційних ризиків Кокса (lifelines)
    
    def fit_cox_survival(
        self,
        df: Optional[pd.DataFrame] = None,
        covariates: Optional[List[str]] = None,
        duration_col: str = "Age",
        event_col: str = "Target",
        penalizer: float = 0.0,
    ) -> Dict[str, Any]:
        if CoxPHFitter is None:
            raise ImportError(
                "Бібліотека 'lifelines' не встановлена. Встановіть її командою: pip install lifelines"
            )

        data_full = self._resolve_df(df)
        selected_cov = list(DEFAULT_COX_COVARIATES) if not covariates else list(covariates)
        selected_cov = [
            c for c in selected_cov if c in data_full.columns and c not in {duration_col, event_col}
        ]
        cols = [duration_col, event_col] + selected_cov
        data = data_full[cols].dropna()

        if data[event_col].sum() < 5:
            raise ValueError(
                "Замало подій (Target=1 < 5) у відфільтрованій вибірці для регресії Кокса."
            )

        active_cov = [c for c in selected_cov if data[c].nunique() > 1]
        data = data[[duration_col, event_col] + active_cov]

        used_penalizer = float(penalizer)
        cph = CoxPHFitter(penalizer=used_penalizer)
        try:
            cph.fit(data, duration_col=duration_col, event_col=event_col)
        except Exception:
            used_penalizer = 0.05
            cph = CoxPHFitter(penalizer=used_penalizer)
            cph.fit(data, duration_col=duration_col, event_col=event_col)

        raw_summary = cph.summary.copy()
        coef_table = pd.DataFrame(
            {
                "Коваріата": [self.label_ua(idx) for idx in raw_summary.index],
                "Код змінної": list(raw_summary.index),
                "log(HR) [coef]": raw_summary["coef"].values,
                "HR [exp(coef)]": raw_summary["exp(coef)"].values,
                "SE(coef)": raw_summary["se(coef)"].values,
                "95% ДІ нижня (log HR)": raw_summary["coef lower 95%"].values,
                "95% ДІ верхня (log HR)": raw_summary["coef upper 95%"].values,
                "p-value": raw_summary["p"].values,
            }
        )

        baseline_surv = cph.baseline_survival_.copy()
        baseline_surv.columns = ["Baseline_Survival"]
        baseline_surv.index.name = "Age"

        lr_test = cph.log_likelihood_ratio_test()
        return {
            "model": cph,
            "summary": {
                "N": int(len(data)),
                "Events": int(data[event_col].sum()),
                "Concordance": float(cph.concordance_index_),
                "Partial_AIC": float(cph.AIC_partial_),
                "Log_Likelihood_Ratio": float(lr_test.test_statistic),
                "LR_pvalue": float(lr_test.p_value),
                "Penalizer": used_penalizer,
            },
            "coef_table": coef_table,
            "baseline_survival": baseline_surv.reset_index(),
        }


if __name__ == "__main__":
    from data_olap import SleepDB

    db = SleepDB(
        db_path="data/sleep_health.db",
        csv_path="data/Sleep_health_and_lifestyle_dataset.csv",
    )
    db.load_csv_etl(force_reload=False)
    df_all = db.get_full_dataframe()

    stats_mod = StatsModule(df_all)

    print("=== 1. КОРЕЛЯЦІЇ З ТРИВАЛІСТЮ СНУ (Пірсон та Спірмен) ===")
    corr_res = stats_mod.compute_correlations(target_col="Sleep Duration")
    print(corr_res["target_summary"].round(4).to_string(index=False))

    print("\n=== 2. 6-ФАКТОРНА ЛІНІЙНА РЕГРЕСІЯ (ENTER) + VIF / TOLERANCE ===")
    ols_res = stats_mod.fit_linear_regression()
    print("Рівняння:", ols_res["equation"])
    for k, v in ols_res["summary"].items():
        print(f"  {k:<22}: {v:.4f}" if isinstance(v, float) else f"  {k:<22}: {v}")
    print(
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
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 3. ПОЛІНОМІАЛЬНА РЕГРЕСІЯ 3-ГО СТЕПЕНЯ (Stress Level -> Sleep Duration) ===")
    poly_res = stats_mod.fit_polynomial_regression(degree=3)
    print("Рівняння:", poly_res["equation"])
    print(
        f"  R^2 = {poly_res['summary']['R2']:.4f} | "
        f"Adj R^2 = {poly_res['summary']['Adj_R2']:.4f} | "
        f"RMSE = {poly_res['summary']['RMSE']:.4f}"
    )
    print(poly_res["degree_comparison"].round(4).to_string(index=False))

    print("\n=== 4. РЕГРЕСІЯ З МЕДИЧНИМИ ПОКАЗНИКАМИ (+ BMI_Code, VIF < 5) ===")
    med_res = stats_mod.fit_medical_regression(include_diastolic=False)
    print(
        f"  R^2 = {med_res['summary']['R2']:.4f} | "
        f"Adj R^2 = {med_res['summary']['Adj_R2']:.4f} | "
        f"Max VIF = {med_res['summary']['Max_VIF']:.4f}"
    )

    print("\n=== 5. ЛОГІСТИЧНА РЕГРЕСІЯ (Target = 1: Наявність розладу сну) ===")
    logit_res = stats_mod.fit_logistic_regression()
    print(
        f"  Метод: {logit_res['method']} | Pseudo R^2 = {logit_res['summary']['Pseudo_R2']:.4f} | "
        f"Accuracy = {logit_res['summary']['Accuracy']:.4f} | ROC-AUC = {logit_res['summary']['ROC_AUC']:.4f}"
    )
    print(
        logit_res["coef_table"][["Фактор", "Коефіцієнт (B)", "Odds Ratio exp(B)", "p-value"]]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 6. РЕГРЕСІЯ ПРОПОРЦІЙНИХ РИЗИКІВ КОКСА (lifelines) ===")
    cox_res = stats_mod.fit_cox_survival()
    print(
        f"  N = {cox_res['summary']['N']} | Подій = {cox_res['summary']['Events']} | "
        f"Concordance = {cox_res['summary']['Concordance']:.4f} | "
        f"Partial AIC = {cox_res['summary']['Partial_AIC']:.2f}"
    )
    print(
        cox_res["coef_table"][["Коваріата", "log(HR) [coef]", "HR [exp(coef)]", "p-value"]]
        .round(4)
        .to_string(index=False)
    )
    print("  Baseline Survival (перші 5 і останні 3 вікові точки):")
    bs = cox_res["baseline_survival"]
    print(pd.concat([bs.head(5), bs.tail(3)]).round(4).to_string(index=False))