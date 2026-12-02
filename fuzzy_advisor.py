"""
fuzzy_advisor.py - Модуль нечіткого логічного виведення (Мамдані з гауссовими ФН та
Сугено 1-го порядку на 9 правил), детектора клінічних відхилень і прикладних рекомендацій.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


RULE_LABELS_9: List[str] = [
    "R1: Сон Короткий І Стрес Високий -> Дуже низька",
    "R2: Сон Норма І Стрес Високий -> Низька",
    "R3: Сон Довгий І Стрес Високий -> Нормальна",
    "R4: Сон Короткий І Стрес Середній -> Низька",
    "R5: Сон Норма І Стрес Середній -> Нормальна",
    "R6: Сон Довгий І Стрес Середній -> Висока",
    "R7: Сон Короткий І Стрес Низький -> Нормальна",
    "R8: Сон Норма І Стрес Низький -> Висока",
    "R9: Сон Довгий І Стрес Низький -> Дуже висока",
]


class FuzzyModule:
    """Окремі нечіткі рушії Мамдані (gaussmf) та Сугено (1-го порядку) + клінічний радник."""

    def __init__(self) -> None:
        self.y_grid = np.linspace(4.0, 10.0, 241)

        # Вихідні гауссові ФН для оптимізованого рушія Мамдані (laba_3.py)
        self.mamdani_gauss_out_mfs: Dict[str, np.ndarray] = {
            "very_low": self.gaussmf(self.y_grid, (0.45, 5.0)),
            "low": self.gaussmf(self.y_grid, (0.45, 6.0)),
            "norm": self.gaussmf(self.y_grid, (0.45, 7.2)),
            "high": self.gaussmf(self.y_grid, (0.45, 8.1)),
            "very_high": self.gaussmf(self.y_grid, (0.45, 9.2)),
        }

        # Вихідні трикутні ФН для базового порівняння Мамдані (laba_4.py)
        self.mamdani_tri_out_mfs: Dict[str, np.ndarray] = {
            "very_low": self.trimf(self.y_grid, (4.0, 4.6, 5.5)),
            "low": self.trimf(self.y_grid, (5.0, 6.0, 7.0)),
            "norm": self.trimf(self.y_grid, (6.2, 7.2, 8.0)),
            "high": self.trimf(self.y_grid, (7.3, 8.1, 8.9)),
            "very_high": self.trimf(self.y_grid, (8.2, 9.1, 10.0)),
        }

    # ------------------------------------------------------------------
    # Базові функції належності
    # ------------------------------------------------------------------
    @staticmethod
    def trimf(x: np.ndarray, params: Tuple[float, float, float]) -> np.ndarray:
        a, b, c = params
        x_arr = np.asarray(x, dtype=float)
        y = np.zeros_like(x_arr, dtype=float)
        if b != a:
            idx1 = (x_arr >= a) & (x_arr <= b)
            y[idx1] = (x_arr[idx1] - a) / (b - a)
        if c != b:
            idx2 = (x_arr > b) & (x_arr <= c)
            y[idx2] = (c - x_arr[idx2]) / (c - b)
        y[x_arr == b] = 1.0
        return np.clip(y, 0.0, 1.0)

    @staticmethod
    def gaussmf(x: np.ndarray, params: Tuple[float, float]) -> np.ndarray:
        sigma, c = params
        x_arr = np.asarray(x, dtype=float)
        return np.exp(-((x_arr - c) ** 2) / (2.0 * (sigma ** 2)))

    # ------------------------------------------------------------------
    # 1. Рушій Мамдані (гауссові функції належності, 9 правил, центроїд)
    # ------------------------------------------------------------------
    def fuzzify_mamdani_gauss(
        self, sleep_duration: float, stress_level: float
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        d = np.array([sleep_duration], dtype=float)
        s = np.array([stress_level], dtype=float)

        d_short = float(self.gaussmf(d, (0.50, 6.0))[0])
        d_norm = float(self.gaussmf(d, (0.45, 7.2))[0])
        d_long = float(self.gaussmf(d, (0.50, 8.3))[0])

        s_low = float(self.gaussmf(s, (0.90, 3.4))[0])
        s_mid = float(self.gaussmf(s, (0.85, 5.5))[0])
        s_high = float(self.gaussmf(s, (0.90, 7.8))[0])
        return (d_short, d_norm, d_long), (s_low, s_mid, s_high)

    def evaluate_mamdani(
        self,
        sleep_duration: float,
        stress_level: float,
        return_details: bool = False,
    ) -> Any:
        """Обчислює оцінку якості сну [4; 10] алгоритмом Мамдані (gaussmf, 9 правил)."""
        (d_short, d_norm, d_long), (s_low, s_mid, s_high) = self.fuzzify_mamdani_gauss(
            sleep_duration, stress_level
        )
        mfs = self.mamdani_gauss_out_mfs
        rules = [
            (min(d_short, s_high), mfs["very_low"]),
            (min(d_norm, s_high), mfs["low"]),
            (min(d_long, s_high), mfs["norm"]),
            (min(d_short, s_mid), mfs["low"]),
            (min(d_norm, s_mid), mfs["norm"]),
            (min(d_long, s_mid), mfs["high"]),
            (min(d_short, s_low), mfs["norm"]),
            (min(d_norm, s_low), mfs["high"]),
            (min(d_long, s_low), mfs["very_high"]),
        ]
        agg = np.maximum.reduce([np.minimum(w, mf) for w, mf in rules])
        score = 7.20 if float(np.sum(agg)) == 0.0 else float(np.sum(self.y_grid * agg) / np.sum(agg))

        if not return_details:
            return score
        return {
            "score": score,
            "y_grid": self.y_grid,
            "aggregated_mf": agg,
            "out_mfs": mfs,
            "rule_weights": [float(r[0]) for r in rules],
            "rule_labels": RULE_LABELS_9,
        }

    def evaluate_mamdani_tri(self, sleep_duration: float, stress_level: float) -> float:
        """Базовий еталон Мамдані з трикутними ФН (9 правил) для порівняльної таблиці."""
        (x1_l, x1_m, x1_h), (x2_l, x2_m, x2_h) = self.fuzzify_sugeno_tri(
            sleep_duration, stress_level
        )
        mfs = self.mamdani_tri_out_mfs
        rules = [
            (min(x1_l, x2_h), mfs["very_low"]),
            (min(x1_m, x2_h), mfs["low"]),
            (min(x1_h, x2_h), mfs["norm"]),
            (min(x1_l, x2_m), mfs["low"]),
            (min(x1_m, x2_m), mfs["norm"]),
            (min(x1_h, x2_m), mfs["high"]),
            (min(x1_l, x2_l), mfs["norm"]),
            (min(x1_m, x2_l), mfs["high"]),
            (min(x1_h, x2_l), mfs["very_high"]),
        ]
        agg = np.maximum.reduce([np.minimum(alpha, mf) for alpha, mf in rules])
        return 7.20 if float(np.sum(agg)) == 0.0 else float(np.sum(self.y_grid * agg) / np.sum(agg))

    # ------------------------------------------------------------------
    # 2. Рушій Сугено 1-го порядку (9 правил, лінійні та константні виходи)
    # ------------------------------------------------------------------
    def fuzzify_sugeno_tri(
        self, sleep_duration: float, stress_level: float
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        x1 = np.array([sleep_duration], dtype=float)
        x2 = np.array([stress_level], dtype=float)

        x1_l = float(self.trimf(x1, (5.0, 5.9, 7.1))[0])
        x1_m = float(self.trimf(x1, (6.2, 7.2, 8.1))[0])
        x1_h = float(self.trimf(x1, (7.3, 8.4, 9.0))[0])

        x2_l = float(self.trimf(x2, (1.0, 3.2, 5.5))[0])
        x2_m = float(self.trimf(x2, (3.8, 5.5, 7.2))[0])
        x2_h = float(self.trimf(x2, (5.6, 7.8, 10.0))[0])
        return (x1_l, x1_m, x1_h), (x2_l, x2_m, x2_h)

    def evaluate_sugeno(
        self,
        sleep_duration: float,
        stress_level: float,
        return_details: bool = False,
    ) -> Any:
        """Обчислює оцінку якості сну алгоритмом Сугено 1-го порядку (9 правил)."""
        (x1_l, x1_m, x1_h), (x2_l, x2_m, x2_h) = self.fuzzify_sugeno_tri(
            sleep_duration, stress_level
        )
        f1 = 5.00
        f2 = 0.55 * sleep_duration - 0.42 * stress_level + 5.30
        f3 = 7.20
        f4 = 0.65 * sleep_duration - 0.35 * stress_level + 4.85
        f5 = 0.70 * sleep_duration - 0.28 * stress_level + 4.15

        rules = [
            (min(x1_l, x2_h), f1),
            (min(x1_m, x2_h), f2),
            (min(x1_h, x2_h), f3),
            (min(x1_l, x2_m), f2),
            (min(x1_m, x2_m), f3),
            (min(x1_h, x2_m), f4),
            (min(x1_l, x2_l), f3),
            (min(x1_m, x2_l), f4),
            (min(x1_h, x2_l), f5),
        ]
        alphas = np.array([r[0] for r in rules], dtype=float)
        z_stars = np.array([r[1] for r in rules], dtype=float)
        score = 7.20 if float(alphas.sum()) == 0.0 else float(np.dot(alphas, z_stars) / alphas.sum())
        score = float(np.clip(score, 4.0, 10.0))

        if not return_details:
            return score
        return {
            "score": score,
            "alphas": alphas,
            "z_stars": z_stars,
            "rule_labels": RULE_LABELS_9,
        }

    # ------------------------------------------------------------------
    # 3. Оцінка точності нечітких систем на вибірці та поверхні відгуку
    # ------------------------------------------------------------------
    def evaluate_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Порівнює точність Мамдані (gaussmf / trimf) та Сугено (1-го порядку) на вибірці."""
        sub = df[["Sleep Duration", "Stress Level", "Quality of Sleep"]].dropna().copy()
        y_true = sub["Quality of Sleep"].astype(float).values
        durs = sub["Sleep Duration"].astype(float).values
        strs = sub["Stress Level"].astype(float).values

        pred_mam_gauss = np.array([self.evaluate_mamdani(d, s) for d, s in zip(durs, strs)])
        pred_sugeno = np.array([self.evaluate_sugeno(d, s) for d, s in zip(durs, strs)])
        pred_mam_tri = np.array([self.evaluate_mamdani_tri(d, s) for d, s in zip(durs, strs)])

        rows = []
        for name, pr in [
            ("1. Мамдані (гауссові ФН gaussmf, 9 правил)", pred_mam_gauss),
            ("2. Сугено 1-го порядку (лінійні виходи, 9 правил)", pred_sugeno),
            ("3. Мамдані базовий (трикутні ФН trimf, 9 правил)", pred_mam_tri),
        ]:
            rmse = float(np.sqrt(np.mean((y_true - pr) ** 2)))
            mae = float(np.mean(np.abs(y_true - pr)))
            ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
            r2 = float(1.0 - np.sum((y_true - pr) ** 2) / ss_tot) if ss_tot > 0 else np.nan
            r_val, _ = stats.pearsonr(y_true, pr) if len(y_true) > 2 else (np.nan, np.nan)
            rows.append(
                {
                    "Нечітка модель (FIS)": name,
                    "R^2": r2,
                    "RMSE": rmse,
                    "MAE": mae,
                    "Кореляція (r)": float(r_val),
                }
            )

        metrics_df = pd.DataFrame(rows)
        sub["Fuzzy_Mamdani"] = pred_mam_gauss
        sub["Fuzzy_Sugeno"] = pred_sugeno
        return {
            "metrics_df": metrics_df,
            "predictions_df": sub,
            "mamdani_r2": float(metrics_df.iloc[0]["R^2"]),
            "sugeno_r2": float(metrics_df.iloc[1]["R^2"]),
        }

    def build_response_surfaces(self, grid_n: int = 25) -> Dict[str, np.ndarray]:
        """Будує 2D-сітки поверхонь відгуку Мамдані та Сугено для візуалізації."""
        d_nodes = np.linspace(5.5, 8.8, grid_n)
        s_nodes = np.linspace(3.0, 8.5, grid_n)
        D_mesh, S_mesh = np.meshgrid(d_nodes, s_nodes)
        Z_mamdani = np.vectorize(lambda d, s: self.evaluate_mamdani(d, s))(D_mesh, S_mesh)
        Z_sugeno = np.vectorize(lambda d, s: self.evaluate_sugeno(d, s))(D_mesh, S_mesh)
        return {
            "D_mesh": D_mesh,
            "S_mesh": S_mesh,
            "Z_mamdani": Z_mamdani,
            "Z_sugeno": Z_sugeno,
        }

    def populate_db_fuzzy_scores(self, db: Any) -> int:
        """Заповнює fuzzy_mamdani_score та fuzzy_sugeno_score для всіх записів Fact_Sleep_Health."""
        df = db.get_full_dataframe()
        updates = []
        for _, row in df.iterrows():
            m_score = round(
                self.evaluate_mamdani(float(row["Sleep Duration"]), float(row["Stress Level"])), 4
            )
            s_score = round(
                self.evaluate_sugeno(float(row["Sleep Duration"]), float(row["Stress Level"])), 4
            )
            updates.append((m_score, s_score, None, int(row["fact_id"])))
        return db.update_fact_scores(updates)

    # ------------------------------------------------------------------
    # 4. Детектор клінічних відхилень і генератор прикладних рекомендацій
    # ------------------------------------------------------------------
    @staticmethod
    def _quality_band(score: float) -> str:
        if score >= 8.2:
            return "Висока якість сну"
        if score >= 7.0:
            return "Нормальна якість сну"
        if score >= 5.8:
            return "Помірно знижена якість сну"
        return "Критично низька якість сну"

    def detect_clinical_deviations(
        self, profile: Dict[str, Any]
    ) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
        """Виявляє відхилення сну, стресу, АТ, ЧСС, активності, кроків та ІМТ від клінічної норми."""
        sleep_dur = float(profile.get("Sleep Duration", 7.0))
        stress = float(profile.get("Stress Level", 5.0))
        sys_bp = float(profile.get("Systolic_BP", 120.0))
        dia_bp = float(profile.get("Diastolic_BP", 80.0))
        hr = float(profile.get("Heart Rate", 70.0))
        activity = float(profile.get("Physical Activity Level", 60.0))
        steps = float(profile.get("Daily Steps", 7000.0))
        bmi = str(profile.get("BMI Category", "Normal")).strip()

        rows: List[Dict[str, str]] = []
        recs: List[Dict[str, str]] = []

        # 1. Тривалість сну
        if sleep_dur < 6.0:
            rows.append(
                {
                    "Показник": "Тривалість сну",
                    "Значення": f"{sleep_dur:.1f} год",
                    "Клінічна норма": "7.0-8.5 год",
                    "Статус": "Критичне відхилення",
                    "Деталізація": f"Дефіцит сну -{7.0 - sleep_dur:.1f} год/добу",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Високий",
                    "Напрямок": "Режим сну",
                    "Рекомендація": (
                        f"Збільшити тривалість сну щонайменше на {7.0 - sleep_dur:.1f} год "
                        "(цільовий коридор 7.0-8.0 год) шляхом фіксованого часу відбою та "
                        "вимкнення екранів за 90 хв до сну."
                    ),
                }
            )
        elif sleep_dur < 7.0:
            rows.append(
                {
                    "Показник": "Тривалість сну",
                    "Значення": f"{sleep_dur:.1f} год",
                    "Клінічна норма": "7.0-8.5 год",
                    "Статус": "Помірне відхилення",
                    "Деталізація": f"Недобір -{7.0 - sleep_dur:.1f} год до нижньої межі норми",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Середній",
                    "Напрямок": "Режим сну",
                    "Рекомендація": (
                        f"Зсунути час засинання на {int(round((7.0 - sleep_dur) * 60))} хв раніше "
                        "для виходу в рекомендований діапазон 7.0-8.5 год."
                    ),
                }
            )
        elif sleep_dur > 9.0:
            rows.append(
                {
                    "Показник": "Тривалість сну",
                    "Значення": f"{sleep_dur:.1f} год",
                    "Клінічна норма": "7.0-8.5 год",
                    "Статус": "Помірне відхилення",
                    "Деталізація": f"Перевищення +{sleep_dur - 8.5:.1f} год (ризик гіперсомнії)",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Середній",
                    "Напрямок": "Режим сну",
                    "Рекомендація": (
                        "Перевірити якість нічного відновлення (можлива фрагментація сну); "
                        "дотримуватися стабільного часу пробудження без денного досипання >30 хв."
                    ),
                }
            )
        else:
            rows.append(
                {
                    "Показник": "Тривалість сну",
                    "Значення": f"{sleep_dur:.1f} год",
                    "Клінічна норма": "7.0-8.5 год",
                    "Статус": "Норма",
                    "Деталізація": "У межах фізіологічного оптимуму",
                }
            )

        # 2. Рівень стресу
        if stress >= 7.0:
            rows.append(
                {
                    "Показник": "Рівень стресу",
                    "Значення": f"{stress:.0f}/10",
                    "Клінічна норма": "<= 4/10",
                    "Статус": "Критичне відхилення",
                    "Деталізація": f"Перевищення на +{stress - 4:.0f} бали (головний предиктор погіршення сну)",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Високий",
                    "Напрямок": "Контроль стресу",
                    "Рекомендація": (
                        "Запровадити щоденний вечірній протокол зниження кортизолу (дихальна "
                        "практика 4-7-8 або прогресивна релаксація 15 хв) та обмежити робочі "
                        "завдання після 20:00; зниження стресу на 2 бали за регресійною моделлю "
                        "додає ~0.54 год сну."
                    ),
                }
            )
        elif stress >= 5.0:
            rows.append(
                {
                    "Показник": "Рівень стресу",
                    "Значення": f"{stress:.0f}/10",
                    "Клінічна норма": "<= 4/10",
                    "Статус": "Помірне відхилення",
                    "Деталізація": "Помірне психоемоційне навантаження",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Середній",
                    "Напрямок": "Контроль стресу",
                    "Рекомендація": (
                        "Додати короткі перерви на відновлення впродовж дня та виключити "
                        "кофеїн після 14:00 для зниження вечірнього збудження."
                    ),
                }
            )
        else:
            rows.append(
                {
                    "Показник": "Рівень стресу",
                    "Значення": f"{stress:.0f}/10",
                    "Клінічна норма": "<= 4/10",
                    "Статус": "Норма",
                    "Деталізація": "Стресове навантаження контрольоване",
                }
            )

        # 3. Артеріальний тиск
        if sys_bp >= 140 or dia_bp >= 90:
            rows.append(
                {
                    "Показник": "Артеріальний тиск",
                    "Значення": f"{sys_bp:.0f}/{dia_bp:.0f} мм рт. ст.",
                    "Клінічна норма": "< 120/80 мм рт. ст.",
                    "Статус": "Критичне відхилення",
                    "Деталізація": "Рівень гіпертензії ст. 2 (сильний маркер Sleep Apnea)",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Високий",
                    "Напрямок": "Кардіоконтроль та апное",
                    "Рекомендація": (
                        "Вести щоденник АТ (ранок/вечір), звернутися до терапевта або кардіолога "
                        "та пройти скринінг на обструктивне апное сну (шкала STOP-Bang / полісомнографія)."
                    ),
                }
            )
        elif sys_bp >= 130 or dia_bp >= 80:
            rows.append(
                {
                    "Показник": "Артеріальний тиск",
                    "Значення": f"{sys_bp:.0f}/{dia_bp:.0f} мм рт. ст.",
                    "Клінічна норма": "< 120/80 мм рт. ст.",
                    "Статус": "Помірне відхилення",
                    "Деталізація": "Гіпертензія ст. 1 (підвищений серцево-судинний ризик)",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Середній",
                    "Напрямок": "Кардіоконтроль",
                    "Рекомендація": (
                        "Обмежити споживання солі (<5 г/добу), контролювати АТ 2 рази на тиждень "
                        "та уникати важкої їжі за 3 год до сну."
                    ),
                }
            )
        elif sys_bp >= 120:
            rows.append(
                {
                    "Показник": "Артеріальний тиск",
                    "Значення": f"{sys_bp:.0f}/{dia_bp:.0f} мм рт. ст.",
                    "Клінічна норма": "< 120/80 мм рт. ст.",
                    "Статус": "Межове значення",
                    "Деталізація": "Підвищений нормальний АТ",
                }
            )
        else:
            rows.append(
                {
                    "Показник": "Артеріальний тиск",
                    "Значення": f"{sys_bp:.0f}/{dia_bp:.0f} мм рт. ст.",
                    "Клінічна норма": "< 120/80 мм рт. ст.",
                    "Статус": "Норма",
                    "Деталізація": "Нормотензивний профіль",
                }
            )

        # 4. Частота серцевих скорочень (ЧСС)
        if hr > 85:
            rows.append(
                {
                    "Показник": "ЧСС у спокої",
                    "Значення": f"{hr:.0f} уд/хв",
                    "Клінічна норма": "60-80 уд/хв",
                    "Статус": "Критичне відхилення",
                    "Деталізація": f"Перевищення верхньої межі на +{hr - 80:.0f} уд/хв",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Високий",
                    "Напрямок": "Серцевий ритм",
                    "Рекомендація": (
                        "Зробити ЕКГ у спокої, оцінити рівень феритину/ТТГ і виключити "
                        "стимулятори (енергетики, міцна кава, нікотин) у другій половині дня."
                    ),
                }
            )
        elif hr > 80:
            rows.append(
                {
                    "Показник": "ЧСС у спокої",
                    "Значення": f"{hr:.0f} уд/хв",
                    "Клінічна норма": "60-80 уд/хв",
                    "Статус": "Помірне відхилення",
                    "Деталізація": "Межово підвищений пульс (ознака симпатичного перенапруження)",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Середній",
                    "Напрямок": "Серцевий ритм",
                    "Рекомендація": (
                        "Додати помірні аеробні навантаження (ходьба в зоні 2) "
                        "для поступового зниження ЧСС спокою."
                    ),
                }
            )
        elif hr < 60:
            rows.append(
                {
                    "Показник": "ЧСС у спокої",
                    "Значення": f"{hr:.0f} уд/хв",
                    "Клінічна норма": "60-80 уд/хв",
                    "Статус": "Межове значення",
                    "Деталізація": "Брадикардія (норма для тренованих, інакше потребує контролю)",
                }
            )
        else:
            rows.append(
                {
                    "Показник": "ЧСС у спокої",
                    "Значення": f"{hr:.0f} уд/хв",
                    "Клінічна норма": "60-80 уд/хв",
                    "Статус": "Норма",
                    "Деталізація": "У межах фізіологічної норми",
                }
            )

        # 5. Фізична активність та добові кроки
        if activity < 45 or steps < 5000:
            rows.append(
                {
                    "Показник": "Фізична активність / кроки",
                    "Значення": f"{activity:.0f} хв / {steps:.0f} кроків",
                    "Клінічна норма": ">= 45 хв і >= 7000 кроків",
                    "Статус": "Помірне відхилення",
                    "Деталізація": "Ознаки гіподинамії",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Середній",
                    "Напрямок": "Фізична активність",
                    "Рекомендація": (
                        "Поступово довести денну активність до 45-60 хв та >= 7000 кроків "
                        "(швидка ходьба вдень, але завершувати інтенсивні тренування "
                        "не пізніше ніж за 3 год до сну)."
                    ),
                }
            )
        elif steps < 7000:
            rows.append(
                {
                    "Показник": "Фізична активність / кроки",
                    "Значення": f"{activity:.0f} хв / {steps:.0f} кроків",
                    "Клінічна норма": ">= 45 хв і >= 7000 кроків",
                    "Статус": "Межове значення",
                    "Деталізація": "Достатній час тренувань, але нижче цільових 7000 кроків",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Низький",
                    "Напрямок": "Фізична активність",
                    "Рекомендація": (
                        "Додати 20-хвилинну денну прогулянку на природному світлі "
                        "для підсилення циркадного ритму."
                    ),
                }
            )
        else:
            rows.append(
                {
                    "Показник": "Фізична активність / кроки",
                    "Значення": f"{activity:.0f} хв / {steps:.0f} кроків",
                    "Клінічна норма": ">= 45 хв і >= 7000 кроків",
                    "Статус": "Норма",
                    "Деталізація": "Достатній рівень рухової активності",
                }
            )

        # 6. Категорія ІМТ
        if bmi in {"Overweight", "Obese"}:
            status_bmi = "Критичне відхилення" if bmi == "Obese" else "Помірне відхилення"
            rows.append(
                {
                    "Показник": "Категорія ІМТ",
                    "Значення": bmi,
                    "Клінічна норма": "Normal",
                    "Статус": status_bmi,
                    "Деталізація": "Підвищений ризик порушень дихання під час сну (OR = 8.91 у Logit)",
                }
            )
            recs.append(
                {
                    "Пріоритет": "Високий" if bmi == "Obese" else "Середній",
                    "Напрямок": "Корекція маси тіла",
                    "Рекомендація": (
                        "Спланувати поступове зниження маси тіла (дефіцит 300-400 ккал/добу) "
                        "та уникати положення на спині під час сну для профілактики обструктивного апное."
                    ),
                }
            )
        else:
            rows.append(
                {
                    "Показник": "Категорія ІМТ",
                    "Значення": bmi,
                    "Клінічна норма": "Normal",
                    "Статус": "Норма",
                    "Деталізація": "Індекс маси тіла в межах норми",
                }
            )

        if not recs:
            recs.append(
                {
                    "Пріоритет": "Профілактика",
                    "Напрямок": "Підтримка режиму",
                    "Рекомендація": (
                        "Усі ключові показники в межах норми. Зберігати поточний графік сну "
                        "(7-8 год), регулярну фізичну активність та профілактичний контроль АТ раз на місяць."
                    ),
                }
            )

        return pd.DataFrame(rows), recs

    def analyze_patient_profile(
        self,
        profile: Dict[str, Any],
        ml_prediction: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Комплексний висновок для калькулятора профілю: Мамдані + Сугено + відхилення + поради."""
        sleep_dur = float(profile["Sleep Duration"])
        stress = float(profile["Stress Level"])

        mam_details = self.evaluate_mamdani(sleep_dur, stress, return_details=True)
        sug_details = self.evaluate_sugeno(sleep_dur, stress, return_details=True)
        mean_score = 0.5 * (mam_details["score"] + sug_details["score"])

        deviations_df, recommendations = self.detect_clinical_deviations(profile)

        if ml_prediction is not None:
            pred_cls = ml_prediction.get("predicted_class", "None")
            risk_prob = float(ml_prediction.get("risk_probability", 0.0))
            if pred_cls == "Sleep Apnea":
                recommendations.insert(
                    0,
                    {
                        "Пріоритет": "Клінічний",
                        "Напрямок": "Прогноз ML: Sleep Apnea",
                        "Рекомендація": (
                            f"Класифікатор оцінив ризик розладу сну у {risk_prob * 100:.1f}% "
                            "із домінуванням Sleep Apnea. Рекомендована очна консультація "
                            "сомнолога та нічна пульсоксиметрія/полісомнографія."
                        ),
                    },
                )
            elif pred_cls == "Insomnia":
                recommendations.insert(
                    0,
                    {
                        "Пріоритет": "Клінічний",
                        "Напрямок": "Прогноз ML: Insomnia",
                        "Рекомендація": (
                            f"Класифікатор оцінив ризик розладу сну у {risk_prob * 100:.1f}% "
                            "із домінуванням Insomnia. Рекомендована когнітивно-поведінкова "
                            "терапія безсоння (КПТ-І) та ведення щоденника сну протягом 14 днів."
                        ),
                    },
                )

        n_critical = int((deviations_df["Статус"] == "Критичне відхилення").sum())
        n_moderate = int((deviations_df["Статус"] == "Помірне відхилення").sum())

        return {
            "mamdani_score": float(mam_details["score"]),
            "sugeno_score": float(sug_details["score"]),
            "mean_fuzzy_score": float(mean_score),
            "quality_band": self._quality_band(mean_score),
            "mamdani_details": mam_details,
            "sugeno_details": sug_details,
            "deviations_df": deviations_df,
            "recommendations": recommendations,
            "n_critical": n_critical,
            "n_moderate": n_moderate,
        }


if __name__ == "__main__":
    from data_olap import SleepDB

    db = SleepDB(
        db_path="data/sleep_health.db",
        csv_path="data/Sleep_health_and_lifestyle_dataset.csv",
    )
    db.load_csv_etl(force_reload=False)
    df_all = db.get_full_dataframe()

    fuzzy = FuzzyModule()

    print("=== 1. ОЦІНКА НЕЧІТКИХ РУШІЇВ МАМДАНІ ТА СУГЕНО НА ВИБІРЦІ (N = 374) ===")
    eval_res = fuzzy.evaluate_dataset(df_all)
    print(eval_res["metrics_df"].round(4).to_string(index=False))

    print("\n=== 2. ПЕРЕВІРКА В КОНТРОЛЬНИХ ТОЧКАХ (RULE VIEWER) ===")
    ctrl_pts = [(6.0, 8.0), (6.5, 7.0), (7.2, 5.0), (8.2, 3.0)]
    ctrl_rows = []
    for d_v, s_v in ctrl_pts:
        sub = df_all[
            (df_all["Sleep Duration"].between(d_v - 0.25, d_v + 0.25))
            & (df_all["Stress Level"] == s_v)
        ]
        fact_m = float(sub["Quality of Sleep"].mean()) if len(sub) > 0 else np.nan
        ctrl_rows.append(
            {
                "Точка [Сон, Стрес]": f"[{d_v:.1f}; {s_v:.1f}]",
                "Факт (Dataset)": round(fact_m, 4) if np.isfinite(fact_m) else np.nan,
                "Мамдані (gaussmf, 9 пр.)": round(fuzzy.evaluate_mamdani(d_v, s_v), 4),
                "Сугено (1-й пор., 9 пр.)": round(fuzzy.evaluate_sugeno(d_v, s_v), 4),
            }
        )
    print(pd.DataFrame(ctrl_rows).to_string(index=False))

    print("\n=== 3. ОНОВЛЕННЯ СКОРІВ МАМДАНІ ТА СУГЕНО В SQLITE (Fact_Sleep_Health) ===")
    updated_rows = fuzzy.populate_db_fuzzy_scores(db)
    print(f"Оновлено рядків у Fact_Sleep_Health: {updated_rows}")

    print("\n=== 4. ТЕСТ ПРОФІЛЮ ПАЦІЄНТА: ДЕТЕКТОР ВІДХИЛЕНЬ І РЕКОМЕНДАЦІЇ ===")
    test_profile = {
        "Age": 48,
        "Sleep Duration": 6.1,
        "Stress Level": 8,
        "Systolic_BP": 138,
        "Diastolic_BP": 88,
        "Heart Rate": 82,
        "Physical Activity Level": 35,
        "Daily Steps": 4200,
        "BMI Category": "Overweight",
    }
    mock_ml = {"predicted_class": "Sleep Apnea", "risk_probability": 0.874}
    adv = fuzzy.analyze_patient_profile(test_profile, ml_prediction=mock_ml)
    print(
        f"Мамдані = {adv['mamdani_score']:.2f} | Сугено = {adv['sugeno_score']:.2f} | "
        f"Інтегральна оцінка = {adv['mean_fuzzy_score']:.2f} ({adv['quality_band']})"
    )
    print(f"Виявлено відхилень: критичних = {adv['n_critical']}, помірних = {adv['n_moderate']}")
    print("\nТаблиця клінічних відхилень:")
    print(adv["deviations_df"].to_string(index=False))
    print("\nСформовані прикладні рекомендації:")
    for idx, rec in enumerate(adv["recommendations"], start=1):
        print(f"  {idx}. [{rec['Пріоритет']} | {rec['Напрямок']}] {rec['Рекомендація']}")