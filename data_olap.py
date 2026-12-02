"""
data_olap.py - Модуль БД SQLite (схема "зірка") та OLAP-операцій для РГР
«Аналіз впливу способу життя людини на загальний стан здоров'я сну засобами інтелектуального аналізу даних».
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


DISORDER_META: Dict[str, Tuple[str, str]] = {
    "None": (
        "Z00.0",
        "Підтримувати стабільний режим сну (7-8 год), регулярну фізичну активність і контроль стресу.",
    ),
    "Insomnia": (
        "G47.0",
        "Знизити вечірній стрес, нормалізувати гігієну сну, обмежити кофеїн/екрани за 2 год до сну; за тривалості >1 міс. звернутися до сомнолога.",
    ),
    "Sleep Apnea": (
        "G47.3",
        "Контролювати артеріальний тиск та індекс маси тіла, уникати сну на спині; рекомендована полісомнографія та консультація сомнолога.",
    ),
}


class SleepDB:
    """Керування реляційною БД SQLite (схема 'зірка') та OLAP-зрізами."""

    def __init__(
        self,
        db_path: str | Path = "data/sleep_health.db",
        csv_path: str | Path = "data/Sleep_health_and_lifestyle_dataset.csv",
    ) -> None:
        self.db_path = Path(db_path)
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            alt_csv = Path("Sleep_health_and_lifestyle_dataset.csv")
            if alt_csv.exists():
                self.csv_path = alt_csv
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    # Допоміжні функції категоризації для таблиць вимірів

    @staticmethod
    def _classify_age_group(age: int) -> str:
        if age <= 34:
            return "27-34"
        if age <= 44:
            return "35-44"
        if age <= 54:
            return "45-54"
        return "55+"

    @staticmethod
    def _classify_cohort_group(age: int) -> str:
        if age <= 35:
            return "27-35 (Молодша)"
        if age <= 45:
            return "36-45 (Середня)"
        if age <= 59:
            return "46-59 (Старша)"
        return "60+ (Поза базовою)"

    @staticmethod
    def _classify_activity_tier(minutes: int) -> str:
        if minutes < 45:
            return "Низька (<45 хв)"
        if minutes < 70:
            return "Помірна (45-69 хв)"
        return "Висока (>=70 хв)"

    @staticmethod
    def _classify_bp_risk(systolic: float, diastolic: float) -> str:
        if systolic >= 140 or diastolic >= 90:
            return "Гіпертензія ст. 2 (>=140/90)"
        if systolic >= 130 or diastolic >= 80:
            return "Гіпертензія ст. 1 (130-139/80-89)"
        if systolic >= 120 and diastolic < 80:
            return "Підвищений (120-129/<80)"
        return "Норма (<120/80)"

    @staticmethod
    def _normalize_bmi(bmi_raw: str) -> str:
        val = str(bmi_raw).strip()
        if val == "Normal Weight":
            return "Normal"
        return val

    # 1. Ініціалізація схеми БД (схема "зірка" + журнал аудиту моделей)

    def init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS Dim_Demographics (
            demo_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id   INTEGER UNIQUE NOT NULL,
            gender      TEXT NOT NULL,
            age         INTEGER NOT NULL,
            age_group   TEXT NOT NULL,
            occupation  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS Dim_Lifestyle (
            lifestyle_id            INTEGER PRIMARY KEY AUTOINCREMENT,
            physical_activity_level INTEGER NOT NULL,
            stress_level            INTEGER NOT NULL,
            daily_steps             INTEGER NOT NULL,
            activity_tier           TEXT NOT NULL,
            UNIQUE(physical_activity_level, stress_level, daily_steps)
        );

        CREATE TABLE IF NOT EXISTS Dim_Clinical (
            clinical_id        INTEGER PRIMARY KEY AUTOINCREMENT,
            bmi_category       TEXT NOT NULL,
            blood_pressure_raw TEXT NOT NULL,
            systolic_bp        REAL NOT NULL,
            diastolic_bp       REAL NOT NULL,
            heart_rate         INTEGER NOT NULL,
            bp_risk_level      TEXT NOT NULL,
            UNIQUE(bmi_category, blood_pressure_raw, heart_rate)
        );

        CREATE TABLE IF NOT EXISTS Dim_Disorder (
            disorder_id         INTEGER PRIMARY KEY AUTOINCREMENT,
            disorder_name       TEXT UNIQUE NOT NULL,
            clinical_code       TEXT NOT NULL,
            base_recommendation TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS Dim_Age_Period (
            age_period_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            age_value       INTEGER UNIQUE NOT NULL,
            period_index_t  INTEGER NOT NULL,
            cohort_group    TEXT NOT NULL,
            season_cycle_s4 INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS Fact_Sleep_Health (
            fact_id             INTEGER PRIMARY KEY AUTOINCREMENT,
            demo_id             INTEGER NOT NULL,
            lifestyle_id        INTEGER NOT NULL,
            clinical_id         INTEGER NOT NULL,
            disorder_id         INTEGER NOT NULL,
            age_period_id       INTEGER NOT NULL,
            sleep_duration      REAL NOT NULL,
            quality_of_sleep    INTEGER NOT NULL,
            target_flag         INTEGER NOT NULL,
            fuzzy_mamdani_score REAL,
            fuzzy_sugeno_score  REAL,
            predicted_risk_prob REAL,
            FOREIGN KEY (demo_id)       REFERENCES Dim_Demographics(demo_id),
            FOREIGN KEY (lifestyle_id)  REFERENCES Dim_Lifestyle(lifestyle_id),
            FOREIGN KEY (clinical_id)   REFERENCES Dim_Clinical(clinical_id),
            FOREIGN KEY (disorder_id)   REFERENCES Dim_Disorder(disorder_id),
            FOREIGN KEY (age_period_id) REFERENCES Dim_Age_Period(age_period_id)
        );

        CREATE TABLE IF NOT EXISTS Model_Audit_Log (
            run_id           INTEGER PRIMARY KEY AUTOINCREMENT,
            fact_id          INTEGER,
            model_name       TEXT NOT NULL,
            hyperparams_text TEXT NOT NULL,
            metric_primary   REAL,
            metric_secondary REAL,
            is_retrained     INTEGER NOT NULL DEFAULT 0,
            created_at       TEXT NOT NULL,
            FOREIGN KEY (fact_id) REFERENCES Fact_Sleep_Health(fact_id)
        );

        CREATE INDEX IF NOT EXISTS idx_fact_demo       ON Fact_Sleep_Health(demo_id);
        CREATE INDEX IF NOT EXISTS idx_fact_disorder   ON Fact_Sleep_Health(disorder_id);
        CREATE INDEX IF NOT EXISTS idx_fact_age_period ON Fact_Sleep_Health(age_period_id);
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    # 2. ETL: завантаження CSV у схему "зірка"
    
    def _get_or_create_lifestyle(
        self, conn: sqlite3.Connection, activity: int, stress: int, steps: int
    ) -> int:
        tier = self._classify_activity_tier(activity)
        conn.execute(
            """
            INSERT OR IGNORE INTO Dim_Lifestyle
                (physical_activity_level, stress_level, daily_steps, activity_tier)
            VALUES (?, ?, ?, ?)
            """,
            (activity, stress, steps, tier),
        )
        row = conn.execute(
            """
            SELECT lifestyle_id FROM Dim_Lifestyle
            WHERE physical_activity_level = ? AND stress_level = ? AND daily_steps = ?
            """,
            (activity, stress, steps),
        ).fetchone()
        return int(row[0])

    def _get_or_create_clinical(
        self,
        conn: sqlite3.Connection,
        bmi: str,
        bp_raw: str,
        systolic: float,
        diastolic: float,
        hr: int,
    ) -> int:
        bmi_clean = self._normalize_bmi(bmi)
        bp_risk = self._classify_bp_risk(systolic, diastolic)
        conn.execute(
            """
            INSERT OR IGNORE INTO Dim_Clinical
                (bmi_category, blood_pressure_raw, systolic_bp, diastolic_bp, heart_rate, bp_risk_level)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (bmi_clean, bp_raw, systolic, diastolic, hr, bp_risk),
        )
        row = conn.execute(
            """
            SELECT clinical_id FROM Dim_Clinical
            WHERE bmi_category = ? AND blood_pressure_raw = ? AND heart_rate = ?
            """,
            (bmi_clean, bp_raw, hr),
        ).fetchone()
        return int(row[0])

    def _get_or_create_disorder(self, conn: sqlite3.Connection, disorder_name: str) -> int:
        name = disorder_name if disorder_name in DISORDER_META else "None"
        code, rec = DISORDER_META[name]
        conn.execute(
            """
            INSERT OR IGNORE INTO Dim_Disorder (disorder_name, clinical_code, base_recommendation)
            VALUES (?, ?, ?)
            """,
            (name, code, rec),
        )
        row = conn.execute(
            "SELECT disorder_id FROM Dim_Disorder WHERE disorder_name = ?",
            (name,),
        ).fetchone()
        return int(row[0])

    def _get_or_create_age_period(
        self, conn: sqlite3.Connection, age_val: int, period_t: Optional[int] = None
    ) -> int:
        row = conn.execute(
            "SELECT age_period_id FROM Dim_Age_Period WHERE age_value = ?",
            (age_val,),
        ).fetchone()
        if row:
            return int(row[0])
        if period_t is None:
            max_t = conn.execute(
                "SELECT COALESCE(MAX(period_index_t), 0) FROM Dim_Age_Period"
            ).fetchone()[0]
            period_t = int(max_t) + 1
        cohort = self._classify_cohort_group(age_val)
        season_s4 = ((period_t - 1) % 4) + 1
        cur = conn.execute(
            """
            INSERT INTO Dim_Age_Period (age_value, period_index_t, cohort_group, season_cycle_s4)
            VALUES (?, ?, ?, ?)
            """,
            (age_val, period_t, cohort, season_s4),
        )
        return int(cur.lastrowid)

    def load_csv_etl(self, force_reload: bool = False) -> Dict[str, Any]:
        """Виконує ETL із CSV у схему 'зірка' SQLite."""
        with self._connect() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM Fact_Sleep_Health").fetchone()[0]
            if existing > 0 and not force_reload:
                return {
                    "status": "already_loaded",
                    "rows_in_fact": int(existing),
                    "table_counts": self.get_table_counts(),
                }

            if force_reload:
                for tbl in [
                    "Model_Audit_Log",
                    "Fact_Sleep_Health",
                    "Dim_Demographics",
                    "Dim_Lifestyle",
                    "Dim_Clinical",
                    "Dim_Disorder",
                    "Dim_Age_Period",
                ]:
                    conn.execute(f"DELETE FROM {tbl};")
                    conn.execute("DELETE FROM sqlite_sequence WHERE name = ?;", (tbl,))

            if not self.csv_path.exists():
                raise FileNotFoundError(f"CSV-файл не знайдено: {self.csv_path}")

            df = pd.read_csv(self.csv_path)
            df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None").astype(str).str.strip()
            bp_parts = df["Blood Pressure"].astype(str).str.split("/", expand=True).astype(float)
            df["Systolic_BP"] = bp_parts[0]
            df["Diastolic_BP"] = bp_parts[1]

            # 1. Заповнюємо Dim_Disorder (3 базові діагнози)
            for d_name in ["None", "Insomnia", "Sleep Apnea"]:
                self._get_or_create_disorder(conn, d_name)

            # 2. Заповнюємо Dim_Age_Period у відсортованому порядку віку (T = 31)
            unique_ages = sorted(df["Age"].astype(int).unique().tolist())
            for idx, age_val in enumerate(unique_ages, start=1):
                self._get_or_create_age_period(conn, age_val, period_t=idx)

            # 3. Заповнюємо Dim_Demographics, Dim_Lifestyle, Dim_Clinical та Fact_Sleep_Health
            for _, row in df.iterrows():
                person_id = int(row["Person ID"])
                gender = str(row["Gender"]).strip()
                age = int(row["Age"])
                occupation = str(row["Occupation"]).strip()
                age_group = self._classify_age_group(age)

                cur_demo = conn.execute(
                    """
                    INSERT INTO Dim_Demographics (person_id, gender, age, age_group, occupation)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (person_id, gender, age, age_group, occupation),
                )
                demo_id = int(cur_demo.lastrowid)

                lifestyle_id = self._get_or_create_lifestyle(
                    conn,
                    activity=int(row["Physical Activity Level"]),
                    stress=int(row["Stress Level"]),
                    steps=int(row["Daily Steps"]),
                )
                clinical_id = self._get_or_create_clinical(
                    conn,
                    bmi=str(row["BMI Category"]),
                    bp_raw=str(row["Blood Pressure"]).strip(),
                    systolic=float(row["Systolic_BP"]),
                    diastolic=float(row["Diastolic_BP"]),
                    hr=int(row["Heart Rate"]),
                )
                disorder_name = str(row["Sleep Disorder"])
                disorder_id = self._get_or_create_disorder(conn, disorder_name)
                age_period_id = self._get_or_create_age_period(conn, age)

                target_flag = 0 if disorder_name == "None" else 1
                conn.execute(
                    """
                    INSERT INTO Fact_Sleep_Health (
                        demo_id, lifestyle_id, clinical_id, disorder_id, age_period_id,
                        sleep_duration, quality_of_sleep, target_flag,
                        fuzzy_mamdani_score, fuzzy_sugeno_score, predicted_risk_prob
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                    """,
                    (
                        demo_id,
                        lifestyle_id,
                        clinical_id,
                        disorder_id,
                        age_period_id,
                        float(row["Sleep Duration"]),
                        int(row["Quality of Sleep"]),
                        target_flag,
                    ),
                )

            conn.commit()

        self.log_model_run(
            model_name="ETL_Star_Schema_Init",
            hyperparams_text=f"source={self.csv_path.name}; normalize_bmi=True; split_bp=True",
            metric_primary=float(len(df)),
            metric_secondary=float(len(unique_ages)),
            is_retrained=False,
        )
        return {
            "status": "loaded",
            "rows_in_fact": len(df),
            "table_counts": self.get_table_counts(),
        }

    # 3. Отримання повної аналітичної вітрини (SQL JOIN усіх таблиць)
    
    def get_full_dataframe(
        self,
        gender: Optional[List[str]] = None,
        age_range: Optional[Tuple[int, int]] = None,
        occupations: Optional[List[str]] = None,
        disorders: Optional[List[str]] = None,
        bmi_categories: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Повертає плоску аналітичну вітрину зі схеми 'зірка' з підтримкою фільтрів."""
        query = """
        SELECT
            f.fact_id,
            d.person_id               AS "Person ID",
            d.gender                  AS "Gender",
            d.age                     AS "Age",
            d.age_group               AS "Age Group",
            d.occupation              AS "Occupation",
            f.sleep_duration          AS "Sleep Duration",
            f.quality_of_sleep        AS "Quality of Sleep",
            l.physical_activity_level AS "Physical Activity Level",
            l.stress_level            AS "Stress Level",
            l.daily_steps             AS "Daily Steps",
            l.activity_tier           AS "Activity Tier",
            c.bmi_category            AS "BMI Category",
            c.blood_pressure_raw      AS "Blood Pressure",
            c.systolic_bp             AS "Systolic_BP",
            c.diastolic_bp            AS "Diastolic_BP",
            c.heart_rate              AS "Heart Rate",
            c.bp_risk_level           AS "BP Risk Level",
            dis.disorder_name         AS "Sleep Disorder",
            dis.clinical_code         AS "Clinical Code",
            dis.base_recommendation   AS "Base Recommendation",
            f.target_flag             AS "Target",
            ap.period_index_t         AS "Period_t",
            ap.cohort_group           AS "Cohort Group",
            ap.season_cycle_s4        AS "Season_s4",
            f.fuzzy_mamdani_score     AS "Fuzzy_Mamdani",
            f.fuzzy_sugeno_score      AS "Fuzzy_Sugeno",
            f.predicted_risk_prob     AS "Predicted_Risk_Prob"
        FROM Fact_Sleep_Health f
        JOIN Dim_Demographics d   ON f.demo_id = d.demo_id
        JOIN Dim_Lifestyle l      ON f.lifestyle_id = l.lifestyle_id
        JOIN Dim_Clinical c       ON f.clinical_id = c.clinical_id
        JOIN Dim_Disorder dis     ON f.disorder_id = dis.disorder_id
        JOIN Dim_Age_Period ap    ON f.age_period_id = ap.age_period_id
        WHERE 1 = 1
        """
        params: List[Any] = []

        if gender:
            placeholders = ",".join(["?"] * len(gender))
            query += f" AND d.gender IN ({placeholders})"
            params.extend(gender)

        if age_range:
            query += " AND d.age BETWEEN ? AND ?"
            params.extend([int(age_range[0]), int(age_range[1])])

        if occupations:
            placeholders = ",".join(["?"] * len(occupations))
            query += f" AND d.occupation IN ({placeholders})"
            params.extend(occupations)

        if disorders:
            placeholders = ",".join(["?"] * len(disorders))
            query += f" AND dis.disorder_name IN ({placeholders})"
            params.extend(disorders)

        if bmi_categories:
            placeholders = ",".join(["?"] * len(bmi_categories))
            query += f" AND c.bmi_category IN ({placeholders})"
            params.extend(bmi_categories)

        query += " ORDER BY d.person_id ASC"

        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    # 4. OLAP-операції: Roll-up, Drill-down, Slice, Dice

    def olap_rollup(self, dimension: str = "cohort_group") -> pd.DataFrame:
        """OLAP Roll-up: узагальнення фактів до рівня обраного виміру."""
        allowed = {
            "cohort_group": "ap.cohort_group",
            "age_group": "d.age_group",
            "gender": "d.gender",
            "occupation": "d.occupation",
            "activity_tier": "l.activity_tier",
            "bp_risk_level": "c.bp_risk_level",
            "bmi_category": "c.bmi_category",
            "disorder_name": "dis.disorder_name",
        }
        if dimension not in allowed:
            raise ValueError(f"Непідтримуваний вимір Roll-up: {dimension}. Доступні: {list(allowed)}")

        col_expr = allowed[dimension]
        sql = f"""
        SELECT
            {col_expr} AS group_key,
            COUNT(f.fact_id) AS n_patients,
            ROUND(AVG(f.sleep_duration), 3) AS avg_sleep_duration,
            ROUND(AVG(f.quality_of_sleep), 3) AS avg_quality_of_sleep,
            ROUND(AVG(l.stress_level), 3) AS avg_stress_level,
            ROUND(AVG(c.systolic_bp), 2) AS avg_systolic_bp,
            ROUND(AVG(l.physical_activity_level), 2) AS avg_activity_min,
            ROUND(100.0 * AVG(f.target_flag), 2) AS disorder_rate_pct
        FROM Fact_Sleep_Health f
        JOIN Dim_Demographics d ON f.demo_id = d.demo_id
        JOIN Dim_Lifestyle l    ON f.lifestyle_id = l.lifestyle_id
        JOIN Dim_Clinical c     ON f.clinical_id = c.clinical_id
        JOIN Dim_Disorder dis   ON f.disorder_id = dis.disorder_id
        JOIN Dim_Age_Period ap  ON f.age_period_id = ap.age_period_id
        GROUP BY {col_expr}
        ORDER BY n_patients DESC
        """
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn)

    def olap_drilldown(self, cohort_group: str) -> pd.DataFrame:
        """OLAP Drill-down: деталізація від вікової когорти до окремих років і діагнозів."""
        sql = """
        SELECT
            ap.cohort_group,
            ap.age_value,
            ap.period_index_t,
            dis.disorder_name,
            COUNT(f.fact_id) AS n_patients,
            ROUND(AVG(f.sleep_duration), 3) AS avg_sleep_duration,
            ROUND(AVG(f.quality_of_sleep), 3) AS avg_quality_of_sleep,
            ROUND(AVG(l.stress_level), 2) AS avg_stress_level,
            ROUND(AVG(c.systolic_bp), 1) AS avg_systolic_bp
        FROM Fact_Sleep_Health f
        JOIN Dim_Lifestyle l    ON f.lifestyle_id = l.lifestyle_id
        JOIN Dim_Clinical c     ON f.clinical_id = c.clinical_id
        JOIN Dim_Disorder dis   ON f.disorder_id = dis.disorder_id
        JOIN Dim_Age_Period ap  ON f.age_period_id = ap.age_period_id
        WHERE ap.cohort_group = ?
        GROUP BY ap.cohort_group, ap.age_value, ap.period_index_t, dis.disorder_name
        ORDER BY ap.age_value ASC, dis.disorder_name ASC
        """
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=[cohort_group])

    def olap_slice(self, dimension: str, value: Any) -> pd.DataFrame:
        """OLAP Slice: фіксація одного виміру та агрегація за діагнозами й когортами."""
        allowed = {
            "gender": "d.gender",
            "occupation": "d.occupation",
            "bmi_category": "c.bmi_category",
            "bp_risk_level": "c.bp_risk_level",
            "activity_tier": "l.activity_tier",
            "disorder_name": "dis.disorder_name",
            "cohort_group": "ap.cohort_group",
        }
        if dimension not in allowed:
            raise ValueError(f"Непідтримуваний вимір Slice: {dimension}")

        col_expr = allowed[dimension]
        sql = f"""
        SELECT
            ap.cohort_group,
            dis.disorder_name,
            COUNT(f.fact_id) AS n_patients,
            ROUND(AVG(f.sleep_duration), 3) AS avg_sleep_duration,
            ROUND(AVG(f.quality_of_sleep), 3) AS avg_quality_of_sleep,
            ROUND(AVG(l.stress_level), 2) AS avg_stress_level,
            ROUND(AVG(c.systolic_bp), 2) AS avg_systolic_bp
        FROM Fact_Sleep_Health f
        JOIN Dim_Demographics d ON f.demo_id = d.demo_id
        JOIN Dim_Lifestyle l    ON f.lifestyle_id = l.lifestyle_id
        JOIN Dim_Clinical c     ON f.clinical_id = c.clinical_id
        JOIN Dim_Disorder dis   ON f.disorder_id = dis.disorder_id
        JOIN Dim_Age_Period ap  ON f.age_period_id = ap.age_period_id
        WHERE {col_expr} = ?
        GROUP BY ap.cohort_group, dis.disorder_name
        ORDER BY ap.cohort_group ASC, n_patients DESC
        """
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=[value])

    def olap_dice(
        self,
        gender: Optional[List[str]] = None,
        age_range: Optional[Tuple[int, int]] = None,
        occupations: Optional[List[str]] = None,
        disorders: Optional[List[str]] = None,
        bmi_categories: Optional[List[str]] = None,
        pivot_index: str = "Cohort Group",
        pivot_columns: str = "Sleep Disorder",
        value_col: str = "Sleep Duration",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """OLAP Dice: багатовимірна фільтрація куба та побудова зведеної таблиці."""
        sub_df = self.get_full_dataframe(
            gender=gender,
            age_range=age_range,
            occupations=occupations,
            disorders=disorders,
            bmi_categories=bmi_categories,
        )
        if sub_df.empty:
            return sub_df, pd.DataFrame()

        pivot = pd.pivot_table(
            sub_df,
            index=pivot_index,
            columns=pivot_columns,
            values=value_col,
            aggfunc="mean",
            margins=True,
            margins_name="Загалом",
        ).round(3)
        return sub_df, pivot

    # 5. Запис нового пацієнта, оновлення скорів і журнал Model_Audit_Log
    
    def add_patient_record(
        self,
        gender: str,
        age: int,
        occupation: str,
        sleep_duration: float,
        quality_of_sleep: int,
        physical_activity_level: int,
        stress_level: int,
        bmi_category: str,
        systolic_bp: float,
        diastolic_bp: float,
        heart_rate: int,
        daily_steps: int,
        sleep_disorder: str = "None",
        fuzzy_mamdani_score: Optional[float] = None,
        fuzzy_sugeno_score: Optional[float] = None,
        predicted_risk_prob: Optional[float] = None,
    ) -> int:
        """Додає новий запис пацієнта в усі таблиці схеми 'зірка' та повертає fact_id."""
        bp_raw = f"{int(round(systolic_bp))}/{int(round(diastolic_bp))}"
        disorder_clean = sleep_disorder if sleep_disorder in DISORDER_META else "None"
        target_flag = 0 if disorder_clean == "None" else 1

        with self._connect() as conn:
            next_pid = conn.execute(
                "SELECT COALESCE(MAX(person_id), 0) + 1 FROM Dim_Demographics"
            ).fetchone()[0]
            cur_demo = conn.execute(
                """
                INSERT INTO Dim_Demographics (person_id, gender, age, age_group, occupation)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(next_pid), gender, int(age), self._classify_age_group(int(age)), occupation),
            )
            demo_id = int(cur_demo.lastrowid)

            lifestyle_id = self._get_or_create_lifestyle(
                conn, int(physical_activity_level), int(stress_level), int(daily_steps)
            )
            clinical_id = self._get_or_create_clinical(
                conn, bmi_category, bp_raw, float(systolic_bp), float(diastolic_bp), int(heart_rate)
            )
            disorder_id = self._get_or_create_disorder(conn, disorder_clean)
            age_period_id = self._get_or_create_age_period(conn, int(age))

            cur_fact = conn.execute(
                """
                INSERT INTO Fact_Sleep_Health (
                    demo_id, lifestyle_id, clinical_id, disorder_id, age_period_id,
                    sleep_duration, quality_of_sleep, target_flag,
                    fuzzy_mamdani_score, fuzzy_sugeno_score, predicted_risk_prob
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    demo_id,
                    lifestyle_id,
                    clinical_id,
                    disorder_id,
                    age_period_id,
                    float(sleep_duration),
                    int(quality_of_sleep),
                    target_flag,
                    fuzzy_mamdani_score,
                    fuzzy_sugeno_score,
                    predicted_risk_prob,
                ),
            )
            conn.commit()
            return int(cur_fact.lastrowid)

    def update_fact_scores(
        self, updates: List[Tuple[Optional[float], Optional[float], Optional[float], int]]
    ) -> int:
        """Пакетно оновлює fuzzy_mamdani_score, fuzzy_sugeno_score та predicted_risk_prob за fact_id."""
        with self._connect() as conn:
            cur = conn.executemany(
                """
                UPDATE Fact_Sleep_Health
                SET fuzzy_mamdani_score = COALESCE(?, fuzzy_mamdani_score),
                    fuzzy_sugeno_score  = COALESCE(?, fuzzy_sugeno_score),
                    predicted_risk_prob = COALESCE(?, predicted_risk_prob)
                WHERE fact_id = ?
                """,
                updates,
            )
            conn.commit()
            return int(cur.rowcount)

    def log_model_run(
        self,
        model_name: str,
        hyperparams_text: str,
        metric_primary: Optional[float] = None,
        metric_secondary: Optional[float] = None,
        fact_id: Optional[int] = None,
        is_retrained: bool = False,
    ) -> int:
        """Фіксує запуск або донавчання моделі в таблиці Model_Audit_Log."""
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO Model_Audit_Log
                    (fact_id, model_name, hyperparams_text, metric_primary, metric_secondary, is_retrained, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact_id,
                    model_name,
                    hyperparams_text,
                    metric_primary,
                    metric_secondary,
                    1 if is_retrained else 0,
                    now_iso,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_audit_log(self, limit: int = 50) -> pd.DataFrame:
        """Повертає журнал запусків та донавчання моделей."""
        sql = """
        SELECT run_id, fact_id, model_name, hyperparams_text,
               metric_primary, metric_secondary, is_retrained, created_at
        FROM Model_Audit_Log
        ORDER BY run_id DESC
        LIMIT ?
        """
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=[int(limit)])

    def get_table_counts(self) -> Dict[str, int]:
        """Повертає кількість записів у кожній таблиці схеми."""
        tables = [
            "Dim_Demographics",
            "Dim_Lifestyle",
            "Dim_Clinical",
            "Dim_Disorder",
            "Dim_Age_Period",
            "Fact_Sleep_Health",
            "Model_Audit_Log",
        ]
        counts: Dict[str, int] = {}
        with self._connect() as conn:
            for tbl in tables:
                counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts


if __name__ == "__main__":
    db = SleepDB(
        db_path="data/sleep_health.db",
        csv_path="data/Sleep_health_and_lifestyle_dataset.csv",
    )
    etl_res = db.load_csv_etl(force_reload=True)

    print("=== 1. ETL ТА СТАТИСТИКА ТАБЛИЦЬ СХЕМИ 'ЗІРКА' ===")
    print(f"Статус ETL: {etl_res['status']} | Завантажено фактів: {etl_res['rows_in_fact']}")
    for tbl, cnt in etl_res["table_counts"].items():
        print(f"  - {tbl:<20}: {cnt}")

    df_full = db.get_full_dataframe()
    print("\n=== 2. ПЕРЕВІРКА БАЗОВИХ МЕТРИК ВИБІРКИ ===")
    print(
        f"N = {len(df_full)} | Вік: {df_full['Age'].min()}-{df_full['Age'].max()} "
        f"(середнє {df_full['Age'].mean():.2f})"
    )
    print(
        f"Systolic_BP: {df_full['Systolic_BP'].mean():.2f} | "
        f"Diastolic_BP: {df_full['Diastolic_BP'].mean():.2f}"
    )
    print(f"Target = 1: {df_full['Target'].sum()} ({df_full['Target'].mean() * 100:.2f}%)")
    print("Розподіл Sleep Disorder:", df_full["Sleep Disorder"].value_counts().to_dict())
    print("Розподіл BMI Category (після очищення):", df_full["BMI Category"].value_counts().to_dict())

    print("\n=== 3. OLAP ROLL-UP (за віковими когортами) ===")
    print(db.olap_rollup("cohort_group").to_string(index=False))

    print("\n=== 4. OLAP DRILL-DOWN (когорта '46-59 (Старша)', перші 8 рядків) ===")
    print(db.olap_drilldown("46-59 (Старша)").head(8).to_string(index=False))

    print("\n=== 5. OLAP SLICE (gender = 'Female') ===")
    print(db.olap_slice("gender", "Female").to_string(index=False))

    print("\n=== 6. OLAP DICE (вік 35-55, діагнози Insomnia/Sleep Apnea -> зведена таблиця) ===")
    sub_dice, pivot_dice = db.olap_dice(
        age_range=(35, 55),
        disorders=["Insomnia", "Sleep Apnea"],
        pivot_index="Cohort Group",
        pivot_columns="Sleep Disorder",
        value_col="Sleep Duration",
    )
    print(f"Відібрано записів Dice: {len(sub_dice)}")
    print(pivot_dice.to_string())

    print("\n=== 7. ТЕСТ ЗАПИСУ НОВОГО ПАЦІЄНТА ТА ЖУРНАЛУ АУДИТУ ===")
    new_fact_id = db.add_patient_record(
        gender="Male",
        age=41,
        occupation="Engineer",
        sleep_duration=6.4,
        quality_of_sleep=6,
        physical_activity_level=45,
        stress_level=7,
        bmi_category="Overweight",
        systolic_bp=134,
        diastolic_bp=86,
        heart_rate=78,
        daily_steps=5200,
        sleep_disorder="Insomnia",
        fuzzy_mamdani_score=5.82,
        fuzzy_sugeno_score=5.95,
        predicted_risk_prob=0.78,
    )
    db.log_model_run(
        model_name="Test_Insert_Check",
        hyperparams_text="smoke_test=True",
        metric_primary=0.912,
        metric_secondary=0.9038,
        fact_id=new_fact_id,
        is_retrained=True,
    )
    print(
        f"Додано тестовий запис fact_id = {new_fact_id} | "
        f"Всього фактів тепер: {db.get_table_counts()['Fact_Sleep_Health']}"
    )
    print(db.get_audit_log(limit=5).to_string(index=False))

    # Повертаємо БД у чистий базовий стан N=374 після smoke-тесту
    db.load_csv_etl(force_reload=True)
    print(
        f"\nБД повернено до базового стану: "
        f"Fact_Sleep_Health = {db.get_table_counts()['Fact_Sleep_Health']}"
    )