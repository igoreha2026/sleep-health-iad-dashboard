"""
ml_timeseries.py - Модуль кластеризації (K-means, Agglomerative, GMM, SOM 5x5),
6 класифікаторів із CV-5 і донавчанням, вікових часових рядів (4253H, SARIMA),
оптимізації порогу ризику (DE) та маршрутизації (ACO).
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import differential_evolution
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller

warnings.filterwarnings("ignore")


DEFAULT_ML_FEATURES: List[str] = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic_BP",
]

BASE5_FEATURES: List[str] = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
]


class MLModule:
    """Кластеризація, класифікація з донавчанням, вікові часові ряди, DE та ACO."""

    def __init__(self, df: Optional[pd.DataFrame] = None) -> None:
        self.df = df.copy() if df is not None else None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_cols: List[str] = list(DEFAULT_ML_FEATURES)
        self.trained_models: Dict[str, Any] = {}
        self.last_eval_result: Optional[Dict[str, Any]] = None

    def _resolve_df(self, df: Optional[pd.DataFrame]) -> pd.DataFrame:
        if df is not None:
            return df.copy()
        if self.df is not None:
            return self.df.copy()
        raise ValueError("Не передано DataFrame для модуля MLModule.")

    @staticmethod
    def _build_classifiers(random_state: int = 42) -> Dict[str, Any]:
        return {
            "Опорні вектори (SVM)": SVC(
                kernel="rbf", probability=True, random_state=random_state
            ),
            "Нейронна мережа (MLP)": MLPClassifier(
                hidden_layer_sizes=(32, 16), max_iter=500, random_state=random_state
            ),
            "Дерево рішень (Decision Tree)": DecisionTreeClassifier(
                max_depth=4, random_state=random_state
            ),
            "Статистичний (Logistic Reg.)": LogisticRegression(
                max_iter=1000, random_state=random_state
            ),
            "Найближчий сусід (k-NN, k=5)": KNeighborsClassifier(n_neighbors=5),
            "Байєсівська (Naive Bayes)": GaussianNB(),
        }

    
    # 1. Кластеризація: K-means (інтерактивний k), ієрархічна, GMM
    
    def run_clustering(
        self,
        df: Optional[pd.DataFrame] = None,
        k: int = 3,
        features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        feat_cols = list(DEFAULT_ML_FEATURES) if not features else list(features)
        feat_cols = [c for c in feat_cols if c in data_full.columns]
        data = data_full[feat_cols + ["Sleep Disorder"]].dropna().copy()

        max_k = min(7, len(data) - 1)
        k = int(max(2, min(k, max_k)))

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data[feat_cols])
        y_true = LabelEncoder().fit_transform(data["Sleep Disorder"])

        elbow_rows = []
        for kk in range(2, max_k + 1):
            km_tmp = KMeans(n_clusters=kk, random_state=42, n_init=10).fit(X_scaled)
            elbow_rows.append(
                {
                    "k": kk,
                    "Inertia (WCSS)": float(km_tmp.inertia_),
                    "Silhouette": float(silhouette_score(X_scaled, km_tmp.labels_)),
                }
            )
        elbow_df = pd.DataFrame(elbow_rows)

        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        km_labels = kmeans.fit_predict(X_scaled)
        data["Cluster_KMeans"] = km_labels

        centroids = pd.DataFrame(
            scaler.inverse_transform(kmeans.cluster_centers_),
            columns=feat_cols,
            index=[f"Кластер {i}" for i in range(k)],
        )
        centroids["N"] = pd.Series(km_labels).value_counts().sort_index().values

        crosstab = pd.crosstab(data["Cluster_KMeans"], data["Sleep Disorder"])
        crosstab.index = [f"Кластер {i}" for i in crosstab.index]

        agg_labels = AgglomerativeClustering(n_clusters=k).fit_predict(X_scaled)
        gmm_labels = GaussianMixture(n_components=k, random_state=42).fit_predict(X_scaled)

        base5_avail = [c for c in BASE5_FEATURES if c in data.columns]
        X_base5 = StandardScaler().fit_transform(data[base5_avail])
        km_base5 = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_base5)

        comparison_df = pd.DataFrame(
            [
                {
                    "Метод кластеризації": f"K-means ({len(feat_cols)} ознак, k={k})",
                    "Silhouette": float(silhouette_score(X_scaled, km_labels)),
                    "Збіг із діагнозами (ARI)": float(adjusted_rand_score(y_true, km_labels)),
                    "Схожість із K-means (ARI)": 1.0,
                },
                {
                    "Метод кластеризації": f"Ієрархічний Agglomerative ({len(feat_cols)} ознак, k={k})",
                    "Silhouette": float(silhouette_score(X_scaled, agg_labels)),
                    "Збіг із діагнозами (ARI)": float(adjusted_rand_score(y_true, agg_labels)),
                    "Схожість із K-means (ARI)": float(adjusted_rand_score(km_labels, agg_labels)),
                },
                {
                    "Метод кластеризації": f"Модельний Gaussian Mixture ({len(feat_cols)} ознак, k={k})",
                    "Silhouette": float(silhouette_score(X_scaled, gmm_labels)),
                    "Збіг із діагнозами (ARI)": float(adjusted_rand_score(y_true, gmm_labels)),
                    "Схожість із K-means (ARI)": float(adjusted_rand_score(km_labels, gmm_labels)),
                },
                {
                    "Метод кластеризації": f"Стабільність: K-means ({len(base5_avail)} базових ознак, k={k})",
                    "Silhouette": float(silhouette_score(X_base5, km_base5)),
                    "Збіг із діагнозами (ARI)": float(adjusted_rand_score(y_true, km_base5)),
                    "Схожість із K-means (ARI)": float(adjusted_rand_score(km_labels, km_base5)),
                },
            ]
        )

        return {
            "k": k,
            "silhouette_kmeans": float(silhouette_score(X_scaled, km_labels)),
            "inertia_kmeans": float(kmeans.inertia_),
            "elbow_df": elbow_df,
            "centroids": centroids,
            "crosstab": crosstab,
            "comparison_df": comparison_df,
            "clustered_df": data,
            "agg_labels": agg_labels,
            "gmm_labels": gmm_labels,
        }

    
    # 2. Самоорганізована карта Кохонена (SOM 5x5)
    
    def run_som(
        self,
        df: Optional[pd.DataFrame] = None,
        grid_h: int = 5,
        grid_w: int = 5,
        epochs: int = 100,
        features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        feat_cols = list(DEFAULT_ML_FEATURES) if not features else list(features)
        feat_cols = [c for c in feat_cols if c in data_full.columns]
        data = data_full[feat_cols + ["Sleep Disorder"]].dropna().copy()

        X_scaled = StandardScaler().fit_transform(data[feat_cols])
        rng = np.random.default_rng(42)

        n_neurons = grid_h * grid_w
        replace_flag = len(X_scaled) < n_neurons
        init_idx = rng.choice(len(X_scaled), size=n_neurons, replace=replace_flag)
        weights = X_scaled[init_idx].reshape(grid_h, grid_w, X_scaled.shape[1]).copy()
        coords = np.array([[(i, j) for j in range(grid_w)] for i in range(grid_h)])

        qe_hist: List[float] = []
        sigma_0 = max(grid_h, grid_w) / 2.0
        for ep in range(epochs):
            lr = 0.5 * np.exp(-ep / max(epochs, 1))
            sigma = sigma_0 * np.exp(-ep / (max(epochs, 1) / np.log(max(sigma_0, 1.1))))
            for x in X_scaled[rng.permutation(len(X_scaled))]:
                bmu = np.unravel_index(
                    np.argmin(np.linalg.norm(weights - x, axis=2)), (grid_h, grid_w)
                )
                h = np.exp(-np.sum((coords - bmu) ** 2, axis=2) / (2.0 * (sigma ** 2)))
                weights += lr * h[:, :, None] * (x - weights)
            dists = np.linalg.norm(weights[None, :, :, :] - X_scaled[:, None, None, :], axis=3)
            qe_hist.append(float(np.mean(np.min(dists.reshape(len(X_scaled), -1), axis=1))))

        u_matrix = np.zeros((grid_h, grid_w))
        for i in range(grid_h):
            for j in range(grid_w):
                nb = [
                    np.linalg.norm(weights[i, j] - weights[i + di, j + dj])
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    if 0 <= i + di < grid_h and 0 <= j + dj < grid_w
                ]
                u_matrix[i, j] = float(np.mean(nb)) if nb else 0.0

        hits = np.zeros((grid_h, grid_w), dtype=int)
        for x in X_scaled:
            bmu = np.unravel_index(
                np.argmin(np.linalg.norm(weights - x, axis=2)), (grid_h, grid_w)
            )
            hits[bmu] += 1

        return {
            "grid_shape": (grid_h, grid_w),
            "epochs": epochs,
            "qe_initial": qe_hist[0],
            "qe_final": qe_hist[-1],
            "qe_history": qe_hist,
            "u_matrix": u_matrix,
            "hits_matrix": hits,
        }

    
    # 3. 6 класифікаторів (Train 2/3, Test 1/3, CV-5) + прогноз та донавчання
    
    def train_and_evaluate_classifiers(
        self,
        df: Optional[pd.DataFrame] = None,
        features: Optional[List[str]] = None,
        test_size: float = 1 / 3,
        cv_folds: int = 5,
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        feat_cols = list(DEFAULT_ML_FEATURES) if not features else list(features)
        feat_cols = [c for c in feat_cols if c in data_full.columns]
        data = data_full[feat_cols + ["Sleep Disorder"]].dropna().copy()

        le = LabelEncoder()
        y = le.fit_transform(data["Sleep Disorder"])
        if len(le.classes_) < 2:
            raise ValueError("У вибірці має бути щонайменше 2 класи Sleep Disorder.")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data[feat_cols])

        min_class_cnt = int(np.bincount(y).min())
        actual_folds = max(2, min(int(cv_folds), min_class_cnt))
        stratify_arg = y if min_class_cnt >= 2 else None

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=stratify_arg
        )
        skf = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)

        classifiers = self._build_classifiers(random_state=42)
        rows = []
        conf_matrices: Dict[str, np.ndarray] = {}
        full_fitted: Dict[str, Any] = {}

        for name, clf in classifiers.items():
            clf.fit(X_train, y_train)
            tr_acc = float(accuracy_score(y_train, clf.predict(X_train)))
            te_pred = clf.predict(X_test)
            te_acc = float(accuracy_score(y_test, te_pred))
            cv_acc = float(cross_val_score(clf, X_scaled, y, cv=skf).mean())
            conf_matrices[name] = confusion_matrix(y_test, te_pred)

            rows.append(
                {
                    "Метод класифікації": name,
                    "Точність Train (2/3)": tr_acc,
                    "Точність Test (1/3)": te_acc,
                    f"Крос-перевірка (CV-{actual_folds})": cv_acc,
                    "Різниця |Train-Test|": abs(tr_acc - te_acc),
                }
            )

            clf_full = self._build_classifiers(random_state=42)[name]
            clf_full.fit(X_scaled, y)
            full_fitted[name] = clf_full

        metrics_df = (
            pd.DataFrame(rows)
            .sort_values(by=f"Крос-перевірка (CV-{actual_folds})", ascending=False)
            .reset_index(drop=True)
        )

        class_dist_df = pd.DataFrame(
            {
                "Клас (Sleep Disorder)": le.classes_,
                "Всього (N)": np.bincount(y),
                "Частка (%)": np.round(np.bincount(y) / len(y) * 100.0, 2),
                "Train (2/3)": np.bincount(y_train, minlength=len(le.classes_)),
                "Test (1/3)": np.bincount(y_test, minlength=len(le.classes_)),
            }
        )

        self.scaler = scaler
        self.label_encoder = le
        self.feature_cols = feat_cols
        self.trained_models = full_fitted

        result = {
            "n_samples": int(len(data)),
            "cv_folds": actual_folds,
            "classes": list(le.classes_),
            "class_dist_df": class_dist_df,
            "metrics_df": metrics_df,
            "confusion_matrices": conf_matrices,
            "best_model_name": str(metrics_df.iloc[0]["Метод класифікації"]),
            "best_cv_acc": float(metrics_df.iloc[0][f"Крос-перевірка (CV-{actual_folds})"]),
            "best_test_acc": float(metrics_df.iloc[0]["Точність Test (1/3)"]),
        }
        self.last_eval_result = result
        return result

    def predict_patient(
        self,
        patient_profile: Dict[str, float],
        model_name: str = "Опорні вектори (SVM)",
        df_for_fit: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Прогнозує клас розладу сну та ймовірність ризику P(Target=1) для одного пацієнта."""
        if not self.trained_models or self.scaler is None or self.label_encoder is None:
            self.train_and_evaluate_classifiers(df=df_for_fit)

        if model_name not in self.trained_models:
            model_name = next(iter(self.trained_models))

        clf = self.trained_models[model_name]
        x_vec = np.array([[float(patient_profile[col]) for col in self.feature_cols]])
        x_scaled = self.scaler.transform(x_vec)

        pred_idx = int(clf.predict(x_scaled)[0])
        pred_label = str(self.label_encoder.inverse_transform([pred_idx])[0])

        probs_raw = clf.predict_proba(x_scaled)[0]
        class_probs = {
            str(cls): float(p) for cls, p in zip(self.label_encoder.classes_, probs_raw)
        }
        none_prob = class_probs.get("None", 0.0)
        risk_prob = float(np.clip(1.0 - none_prob, 0.0, 1.0))

        return {
            "model_name": model_name,
            "predicted_class": pred_label,
            "risk_probability": risk_prob,
            "class_probabilities": class_probs,
        }

    def retrain_after_insert(
        self,
        db: Any,
        fact_id: Optional[int] = None,
        model_name: str = "Опорні вектори (SVM)",
    ) -> Dict[str, Any]:
        """Донавчає класифікатори після додавання нового запису в БД та пише лог у Model_Audit_Log."""
        df_updated = db.get_full_dataframe()
        self.df = df_updated
        eval_res = self.train_and_evaluate_classifiers(df=df_updated)

        row_m = eval_res["metrics_df"]
        selected_row = row_m[row_m["Метод класифікації"] == model_name]
        if selected_row.empty:
            selected_row = row_m.iloc[[0]]
            model_name = str(selected_row.iloc[0]["Метод класифікації"])

        cv_col = f"Крос-перевірка (CV-{eval_res['cv_folds']})"
        cv_score = float(selected_row.iloc[0][cv_col])
        test_score = float(selected_row.iloc[0]["Точність Test (1/3)"])

        run_id = db.log_model_run(
            model_name=model_name,
            hyperparams_text=(
                f"retrain_N={eval_res['n_samples']}; "
                f"features={len(self.feature_cols)}; cv={eval_res['cv_folds']}"
            ),
            metric_primary=cv_score,
            metric_secondary=test_score,
            fact_id=fact_id,
            is_retrained=True,
        )
        eval_res["audit_run_id"] = run_id
        eval_res["retrained_model"] = model_name
        return eval_res

    
    # 4. Вікові часові ряди (T=31), декомпозиція s=4, фільтр 4253H, SARIMA, CCF
    
    def analyze_time_series(
        self,
        df: Optional[pd.DataFrame] = None,
        forecast_steps: int = 10,
        seasonal_period: int = 4,
        ses_alpha: float = 0.35,
    ) -> Dict[str, Any]:
        data_full = self._resolve_df(df)
        ts_df = (
            data_full.groupby("Age")[
                ["Sleep Duration", "Stress Level", "Systolic_BP", "Physical Activity Level"]
            ]
            .mean()
            .reset_index()
            .sort_values("Age")
            .reset_index(drop=True)
        )
        ts_df["t"] = np.arange(1, len(ts_df) + 1)
        y = ts_df["Sleep Duration"].astype(float)
        n_periods = len(y)

        if n_periods < 10:
            raise ValueError(
                "Замало унікальних вікових періодів (потрібно >= 10) для аналізу часових рядів."
            )

        # 4.1 Критерій серій (перевірка тренду)
        ts_vals = y.values
        median_val = float(np.median(ts_vals))
        runs, n1, n2 = 1, 0, 0
        for i in range(len(ts_vals)):
            if ts_vals[i] >= median_val:
                n1 += 1
            else:
                n2 += 1
            if i > 0 and (
                (ts_vals[i] >= median_val and ts_vals[i - 1] < median_val)
                or (ts_vals[i] < median_val and ts_vals[i - 1] >= median_val)
            ):
                runs += 1
        expected_runs = ((2.0 * n1 * n2) / max(n1 + n2, 1)) + 1.0
        denom = ((n1 + n2) ** 2) * max(n1 + n2 - 1, 1)
        var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2)) / denom if denom > 0 else 0.0
        std_runs = float(np.sqrt(max(var_runs, 0.0)))
        z_runs = (runs - expected_runs) / std_runs if std_runs > 0 else 0.0
        p_runs = float(2.0 * (1.0 - stats.norm.cdf(abs(z_runs))))

        # 4.2 Лінійний тренд, ADF та адитивна декомпозиція (s = 4)
        trend_mod = sm.OLS(y, sm.add_constant(ts_df["t"])).fit()
        adf_stat, adf_p, *_ = adfuller(y)

        s_period = min(int(seasonal_period), max(2, n_periods // 3))
        decomp = seasonal_decompose(y, model="additive", period=s_period)

        # 4.3 Згладжування та робастний фільтр 4253H
        sma_4 = y.rolling(window=4).mean()
        med_5 = y.rolling(window=5, center=True).median()
        ses_vals = (
            SimpleExpSmoothing(y, initialization_method="estimated")
            .fit(smoothing_level=float(ses_alpha), optimized=False)
            .fittedvalues
        )
        f_m5 = y.rolling(window=5, center=True, min_periods=1).median()
        f_m3 = f_m5.rolling(window=3, center=True, min_periods=1).median()
        w3 = np.array([0.25, 0.50, 0.25])
        filt_4253 = f_m3.rolling(window=3, center=True, min_periods=1).apply(
            lambda w: float(np.mean(w)) if len(w) < 3 else float(np.sum(w * w3)), raw=True
        )

        smoothing_df = pd.DataFrame(
            {
                "Метод згладжування / фільтрації": [
                    "1. Вихідний ряд (без оброблення)",
                    "2. Ковзне середнє (SMA, m=4)",
                    "3. Ковзна медіана (Median, m=5)",
                    f"4. Експоненціальне згладжування (SES, alpha={ses_alpha:.2f})",
                    "5. Робастний фільтр 4253H",
                ],
                "Середнє": [y.mean(), sma_4.mean(), med_5.mean(), ses_vals.mean(), filt_4253.mean()],
                "СКВ (std)": [y.std(), sma_4.std(), med_5.std(), ses_vals.std(), filt_4253.std()],
                "Зниження дисперсії (%)": [
                    0.0,
                    (1.0 - sma_4.var() / y.var()) * 100.0,
                    (1.0 - med_5.var() / y.var()) * 100.0,
                    (1.0 - ses_vals.var() / y.var()) * 100.0,
                    (1.0 - filt_4253.var() / y.var()) * 100.0,
                ],
            }
        )

        # 4.4 Бокс-Дженкінс: порівняння ARIMA та SARIMA + прогноз
        y_log = np.log(np.clip(y.values, 0.1, None))
        candidates = [
            ((1, 1, 0), (0, 0, 0, 0), "ARIMA(1,1,0)"),
            ((0, 1, 1), (0, 0, 0, 0), "ARIMA(0,1,1)"),
            ((1, 1, 1), (0, 0, 0, 0), "ARIMA(1,1,1)"),
            ((1, 1, 1), (1, 1, 1, s_period), f"SARIMA(1,1,1)(1,1,1)_{s_period}"),
        ]

        arima_rows = []
        fitted_models: Dict[str, Any] = {}
        for order, s_order, name in candidates:
            try:
                m = SARIMAX(
                    y_log,
                    order=order,
                    seasonal_order=s_order,
                    trend="c",
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                ).fit(disp=False, maxiter=300, cov_type="approx")
                resid = m.resid[5:] if s_order[1] > 0 else m.resid[1:]
                nlags = min(10, max(1, len(resid) - 2))
                _, _, _, q_pval = acf(resid, nlags=nlags, qstat=True, alpha=0.05)
                arima_rows.append(
                    {
                        "Модель": name,
                        "Log-Likelihood": float(m.llf),
                        "AIC": float(m.aic),
                        "BIC": float(m.bic),
                        "sigma2": float(m.params[-1]),
                        "Ljung-Box p-val": float(q_pval[-1]),
                    }
                )
                fitted_models[name] = m
            except Exception:
                continue

        arima_table = pd.DataFrame(arima_rows)
        sarima_key = f"SARIMA(1,1,1)(1,1,1)_{s_period}"
        best_model = fitted_models.get(sarima_key) or next(iter(fitted_models.values()))
        used_model_name = sarima_key if sarima_key in fitted_models else next(iter(fitted_models))

        steps = int(max(1, min(forecast_steps, 15)))
        fc = best_model.get_forecast(steps=steps)
        fc_mean = np.exp(fc.predicted_mean)
        fc_ci = np.exp(fc.conf_int(alpha=0.10))
        forecast_df = pd.DataFrame(
            {
                "Період (t)": np.arange(n_periods + 1, n_periods + steps + 1),
                "Прогноз (год)": fc_mean,
                "Нижня межа 90% ДІ": fc_ci[:, 0],
                "Верхня межа 90% ДІ": fc_ci[:, 1],
                "Ширина 90% ДІ": fc_ci[:, 1] - fc_ci[:, 0],
            }
        )

        # 4.5 Взаємна кореляція (CCF)
        lags = list(range(0, min(6, n_periods - 2)))
        ccf_df = pd.DataFrame(
            {
                "Лаг (k)": lags,
                "CCF: Stress(t-k) -> Sleep(t)": [
                    float(y.corr(ts_df["Stress Level"].shift(k))) for k in lags
                ],
                "CCF: Systolic_BP(t-k) -> Sleep(t)": [
                    float(y.corr(ts_df["Systolic_BP"].shift(k))) for k in lags
                ],
                "CCF: Activity(t-k) -> Sleep(t)": [
                    float(y.corr(ts_df["Physical Activity Level"].shift(k))) for k in lags
                ],
            }
        )

        series_df = pd.DataFrame(
            {
                "Age": ts_df["Age"],
                "t": ts_df["t"],
                "Observed": y,
                "Linear_Trend": trend_mod.fittedvalues,
                "Decomp_Trend": decomp.trend,
                "Seasonal": decomp.seasonal,
                "Residual": decomp.resid,
                "SMA_4": sma_4,
                "Median_5": med_5,
                "SES": ses_vals,
                "Filter_4253H": filt_4253,
                "Stress_Mean": ts_df["Stress Level"],
            }
        )

        return {
            "n_periods": n_periods,
            "runs_test": {
                "runs": int(runs),
                "expected_runs": float(expected_runs),
                "z_stat": float(z_runs),
                "p_value": p_runs,
            },
            "trend_summary": {
                "intercept": float(trend_mod.params["const"]),
                "slope": float(trend_mod.params["t"]),
                "R2": float(trend_mod.rsquared),
                "p_value": float(trend_mod.f_pvalue),
                "adf_stat": float(adf_stat),
                "adf_pvalue": float(adf_p),
            },
            "seasonal_indices": np.round(decomp.seasonal[:s_period].values, 4).tolist(),
            "arima_table": arima_table,
            "used_forecast_model": used_model_name,
            "sarima_aic": float(best_model.aic),
            "forecast_df": forecast_df,
            "ccf_df": ccf_df,
            "smoothing_df": smoothing_df,
            "series_df": series_df,
        }

    
    # 5. Еволюційна оптимізація порогу ризику (Differential Evolution - DE)
    
    def optimize_risk_threshold_de(
        self,
        df: Optional[pd.DataFrame] = None,
        features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Оптимізує поріг бінарної класифікації ризику P(Target=1) >= tau методом DE."""
        data_full = self._resolve_df(df)
        feat_cols = list(DEFAULT_ML_FEATURES) if not features else list(features)
        feat_cols = [c for c in feat_cols if c in data_full.columns]
        data = data_full[feat_cols + ["Target"]].dropna().copy()

        X_scaled = StandardScaler().fit_transform(data[feat_cols])
        y_bin = data["Target"].astype(int).values
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        svm_bin = SVC(kernel="rbf", probability=True, random_state=42)
        oof_probs = cross_val_predict(
            svm_bin, X_scaled, y_bin, cv=skf, method="predict_proba"
        )[:, 1]

        base_pred = (oof_probs >= 0.50).astype(int)
        base_f1 = float(f1_score(y_bin, base_pred))
        base_acc = float(accuracy_score(y_bin, base_pred))

        history: List[float] = []

        def objective(params: np.ndarray) -> float:
            tau = float(params[0])
            preds = (oof_probs >= tau).astype(int)
            return -float(f1_score(y_bin, preds))

        def callback(xk: np.ndarray, convergence: float = 0.0) -> None:
            history.append(-objective(xk))

        res = differential_evolution(
            objective,
            bounds=[(0.15, 0.85)],
            seed=42,
            maxiter=25,
            popsize=12,
            tol=1e-4,
            callback=callback,
            polish=False,
        )
        best_tau = float(res.x[0])
        opt_pred = (oof_probs >= best_tau).astype(int)
        opt_f1 = float(f1_score(y_bin, opt_pred))
        opt_acc = float(accuracy_score(y_bin, opt_pred))

        return {
            "baseline_threshold": 0.50,
            "baseline_f1": base_f1,
            "baseline_acc": base_acc,
            "optimal_threshold": best_tau,
            "optimal_f1": opt_f1,
            "optimal_acc": opt_acc,
            "de_iterations": int(res.nit),
            "history_f1": history,
        }

    
    # 6. Мурашиний алгоритм (ACO) для маршрутизації профілів пацієнтів (TSP)
    
    def run_aco_routing(
        self,
        df: Optional[pd.DataFrame] = None,
        n_nodes: int = 8,
        n_ants: int = 20,
        n_iter: int = 50,
    ) -> Dict[str, Any]:
        """Знаходить оптимальний замкнутий маршрут обходу профілів пацієнтів алгоритмом ACO."""
        data_full = self._resolve_df(df)
        sub = data_full[["Age", "Systolic_BP"]].dropna()
        n_nodes = int(max(4, min(n_nodes, len(sub))))

        scaler = StandardScaler()
        X_sub = scaler.fit_transform(sub)
        km = KMeans(n_clusters=n_nodes, random_state=42, n_init=10).fit(X_sub)
        cities_scaled = km.cluster_centers_
        cities_orig = scaler.inverse_transform(cities_scaled)

        dist_m = np.array(
            [
                [
                    float(np.linalg.norm(cities_scaled[i] - cities_scaled[j]))
                    if i != j
                    else np.inf
                    for j in range(n_nodes)
                ]
                for i in range(n_nodes)
            ]
        )
        pher = np.ones((n_nodes, n_nodes))
        vis = 1.0 / dist_m

        rng = np.random.default_rng(42)
        best_len = np.inf
        best_tour: List[int] = list(range(n_nodes))
        hist_best: List[float] = []
        hist_mean: List[float] = []

        for _ in range(n_iter):
            tours, lengths = [], []
            for _ in range(n_ants):
                visited = [int(rng.integers(0, n_nodes))]
                for _ in range(n_nodes - 1):
                    curr = visited[-1]
                    unvis = [c for c in range(n_nodes) if c not in visited]
                    probs = np.array(
                        [(pher[curr, nxt] ** 1.0) * (vis[curr, nxt] ** 2.0) for nxt in unvis],
                        dtype=float,
                    )
                    probs /= probs.sum()
                    visited.append(int(rng.choice(unvis, p=probs)))
                tour_len = float(
                    sum(dist_m[visited[k], visited[(k + 1) % n_nodes]] for k in range(n_nodes))
                )
                tours.append(visited)
                lengths.append(tour_len)
                if tour_len < best_len:
                    best_len = tour_len
                    best_tour = visited.copy()

            pher *= 1.0 - 0.15
            for t_route, t_len in zip(tours, lengths):
                for k in range(n_nodes):
                    a, b = t_route[k], t_route[(k + 1) % n_nodes]
                    pher[a, b] += 10.0 / t_len
                    pher[b, a] += 10.0 / t_len

            hist_best.append(float(best_len))
            hist_mean.append(float(np.mean(lengths)))

        nodes_df = pd.DataFrame(
            {
                "Вузол": list(range(n_nodes)),
                "Середній вік": np.round(cities_orig[:, 0], 1),
                "Середній Systolic_BP": np.round(cities_orig[:, 1], 1),
                "Z_Age": np.round(cities_scaled[:, 0], 3),
                "Z_Systolic_BP": np.round(cities_scaled[:, 1], 3),
            }
        )

        return {
            "n_nodes": n_nodes,
            "best_tour": best_tour,
            "best_tour_closed": best_tour + [best_tour[0]],
            "best_length": float(best_len),
            "hist_best": hist_best,
            "hist_mean": hist_mean,
            "cities_scaled": cities_scaled,
            "cities_orig": cities_orig,
            "nodes_df": nodes_df,
        }


if __name__ == "__main__":
    from data_olap import SleepDB

    db = SleepDB(
        db_path="data/sleep_health.db",
        csv_path="data/Sleep_health_and_lifestyle_dataset.csv",
    )
    db.load_csv_etl(force_reload=False)
    df_all = db.get_full_dataframe()

    ml = MLModule(df_all)

    print("=== 1. КЛАСТЕРИЗАЦІЯ (K-means k=3, Agglomerative, GMM) ===")
    cl_res = ml.run_clustering(k=3)
    print(
        f"K-means (k=3): Silhouette = {cl_res['silhouette_kmeans']:.4f} | "
        f"Inertia = {cl_res['inertia_kmeans']:.2f}"
    )
    print("\nКрива ліктя та Силуету (k=2..7):")
    print(cl_res["elbow_df"].round(4).to_string(index=False))
    print("\nПорівняння 4 процедур кластеризації:")
    print(cl_res["comparison_df"].round(4).to_string(index=False))
    print("\nКрос-таблиця (Кластери K-means vs Sleep Disorder):")
    print(cl_res["crosstab"].to_string())

    print("\n=== 2. САМООРГАНІЗОВАНА КАРТА КОХОНЕНА (SOM 5x5) ===")
    som_res = ml.run_som(grid_h=5, grid_w=5, epochs=100)
    print(
        f"SOM 5x5: Початкова QE = {som_res['qe_initial']:.4f} -> "
        f"Кінцева QE = {som_res['qe_final']:.4f}"
    )
    print("U-матриця (5x5):")
    print(pd.DataFrame(som_res["u_matrix"]).round(3).to_string())

    print("\n=== 3. 6 КЛАСИФІКАТОРІВ (Train 2/3, Test 1/3, CV-5) ===")
    clf_res = ml.train_and_evaluate_classifiers()
    print(clf_res["metrics_df"].round(4).to_string(index=False))
    print(
        f"Найкраща модель за CV-5: {clf_res['best_model_name']} "
        f"(CV-5 = {clf_res['best_cv_acc']:.4f}, Test = {clf_res['best_test_acc']:.4f})"
    )

    sample_patient = {
        "Age": 48,
        "Sleep Duration": 6.1,
        "Quality of Sleep": 6,
        "Physical Activity Level": 40,
        "Stress Level": 8,
        "Heart Rate": 80,
        "Daily Steps": 4500,
        "Systolic_BP": 138,
    }
    pred_sample = ml.predict_patient(sample_patient)
    print(
        f"\nТестовий прогноз пацієнта (SVM): клас = {pred_sample['predicted_class']}, "
        f"ризик P(Target=1) = {pred_sample['risk_probability']:.4f}"
    )
    print(
        "Ймовірності класів:",
        {k: round(v, 4) for k, v in pred_sample["class_probabilities"].items()},
    )

    print("\n=== 4. ВІКОВІ ЧАСОВІ РЯДИ (T=31), ФІЛЬТР 4253H ТА SARIMA ===")
    ts_res = ml.analyze_time_series(forecast_steps=10)
    print(
        f"Періодів T = {ts_res['n_periods']} | Тренд R^2 = {ts_res['trend_summary']['R2']:.4f} "
        f"(p = {ts_res['trend_summary']['p_value']:.4f}) | "
        f"ADF p = {ts_res['trend_summary']['adf_pvalue']:.4f}"
    )
    print(
        f"Критерій серій: runs = {ts_res['runs_test']['runs']} "
        f"(очікувано {ts_res['runs_test']['expected_runs']:.2f}, "
        f"p = {ts_res['runs_test']['p_value']:.4f})"
    )
    print("\nПорівняння моделей ARIMA/SARIMA:")
    print(ts_res["arima_table"].round(4).to_string(index=False))
    print("\nПорівняння методів згладжування та фільтрації (включно з 4253H):")
    print(ts_res["smoothing_df"].round(4).to_string(index=False))
    print("\nПрогноз SARIMA (перші 5 кроків):")
    print(ts_res["forecast_df"].head(5).round(4).to_string(index=False))

    print("\n=== 5. ОПТИМІЗАЦІЯ ПОРОГУ РИЗИКУ (DIFFERENTIAL EVOLUTION - DE) ===")
    de_res = ml.optimize_risk_threshold_de()
    print(
        f"Базовий поріг = {de_res['baseline_threshold']:.2f} "
        f"(F1 = {de_res['baseline_f1']:.4f}, Acc = {de_res['baseline_acc']:.4f}) -> "
        f"Оптимальний DE поріг = {de_res['optimal_threshold']:.4f} "
        f"(F1 = {de_res['optimal_f1']:.4f}, Acc = {de_res['optimal_acc']:.4f})"
    )

    print("\n=== 6. МУРАШИНИЙ АЛГОРИТМ МАРШРУТИЗАЦІЇ (ACO, 8 ВУЗЛІВ) ===")
    aco_res = ml.run_aco_routing(n_nodes=8, n_ants=20, n_iter=50)
    print(
        f"Оптимальний маршрут ACO: {' -> '.join(map(str, aco_res['best_tour_closed']))} | "
        f"L_min = {aco_res['best_length']:.4f}"
    )