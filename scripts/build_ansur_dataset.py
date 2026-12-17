#!/usr/bin/env python3
"""Build rule-labeled demo cases from ANSUR II measurements or published summaries.

ANSUR II contains anthropometry, not amputation, mobility, prescription, or outcome
records. The functional scenarios below are simulated and K-Level labels are derived
from the explicit goal-to-level rule. This is training data for a software demo, not
clinical evidence or a validated prediction dataset.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT = DATA_DIR / "training_cases.csv"
REQUIRED_MEASUREMENTS = (
    "weightkg",
    "stature",
    "thighcircumference",
    "calfcircumference",
    "forearmhandlength",
    "wristcircumference",
)
GOAL_TO_LEVEL = {
    "No safe ambulation": "K0",
    "Household": "K1",
    "Limited community": "K2",
    "Community": "K3",
    "High activity": "K4",
}
GOAL_DISTRIBUTION = (
    "No safe ambulation",
    "Household",
    "Limited community",
    "Community",
    "High activity",
)
GOAL_PROBABILITIES = (0.08, 0.18, 0.20, 0.40, 0.14)
DISTANCE_BY_GOAL = {
    "No safe ambulation": 0.0,
    "Household": 100.0,
    "Limited community": 350.0,
    "Community": 1500.0,
    "High activity": 3000.0,
}

# Approximate sex-specific means and standard deviations (cm, except weight kg)
# transcribed from published ANSUR II summary distributions. When source CSVs are
# available, the fallback is bypassed and measured rows are used instead.
FALLBACK_DISTRIBUTIONS = {
    "Male": {
        "means": (175.6, 85.6, 59.0, 39.0, 49.0, 17.8),
        "sds": (7.0, 15.0, 6.0, 3.8, 3.0, 1.5),
    },
    "Female": {
        "means": (162.8, 70.2, 56.5, 36.8, 44.5, 16.3),
        "sds": (6.5, 14.0, 6.0, 3.4, 2.7, 1.3),
    },
}
FALLBACK_CORRELATION = np.array([
    [1.00, 0.42, 0.28, 0.25, 0.62, 0.35],
    [0.42, 1.00, 0.48, 0.42, 0.28, 0.30],
    [0.28, 0.48, 1.00, 0.65, 0.25, 0.24],
    [0.25, 0.42, 0.65, 1.00, 0.21, 0.23],
    [0.62, 0.28, 0.25, 0.21, 1.00, 0.50],
    [0.35, 0.30, 0.24, 0.23, 0.50, 1.00],
])
ANTHROPOMETRY_COLUMNS = [
    "stature_cm",
    "body_weight_kg",
    "thigh_circumference_cm",
    "calf_circumference_cm",
    "forearm_hand_length_cm",
    "wrist_circumference_cm",
]
OUTPUT_COLUMNS = [
    "age",
    "sex",
    "amputation_level",
    "ambulatory_goal",
    "home_distance_m",
    "body_weight_kg",
    "balance_score",
    "cognition",
    "transfemoral_residual_length_cm",
    "comorbidity_count",
    *ANTHROPOMETRY_COLUMNS[:1],
    *ANTHROPOMETRY_COLUMNS[2:],
    "k_level",
    "anthropometry_source",
    "label_method",
]


def _normalize_column(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def _sex_value(value) -> str:
    normalized = str(value).strip().lower()
    if normalized in {"m", "male", "1"}:
        return "Male"
    if normalized in {"f", "female", "2"}:
        return "Female"
    raise ValueError(f"Unrecognized sex/gender value in combined ANSUR CSV: {value!r}")


def _read_ansur_sources() -> list[tuple[pd.DataFrame, str]]:
    combined_path = DATA_DIR / "ansur2.csv"
    if combined_path.exists():
        return [(pd.read_csv(combined_path), "combined")]
    sources = []
    for filename, sex in (("ansur2_male.csv", "Male"), ("ansur2_female.csv", "Female")):
        path = DATA_DIR / filename
        if path.exists():
            sources.append((pd.read_csv(path), sex))
    return sources


def _raw_anthropometry(sources: list[tuple[pd.DataFrame, str]]) -> list[dict]:
    records = []
    for frame, source_sex in sources:
        columns = {_normalize_column(column): column for column in frame.columns}
        missing = [field for field in REQUIRED_MEASUREMENTS if field not in columns]
        if missing:
            raise ValueError(
                f"ANSUR CSV is missing required columns {missing}; expected: "
                + ", ".join(REQUIRED_MEASUREMENTS)
            )
        sex_column = columns.get("sex") or columns.get("gender")
        if source_sex == "combined" and sex_column is None:
            raise ValueError("Combined data/ansur2.csv must include a sex or gender column.")
        age_column = columns.get("age")
        for _, row in frame.iterrows():
            sex = _sex_value(row[sex_column]) if source_sex == "combined" else source_sex
            try:
                weight = float(row[columns["weightkg"]])
                measurements_cm = {
                    "stature_cm": float(row[columns["stature"]]) / 10.0,
                    "thigh_circumference_cm": float(row[columns["thighcircumference"]]) / 10.0,
                    "calf_circumference_cm": float(row[columns["calfcircumference"]]) / 10.0,
                    "forearm_hand_length_cm": float(row[columns["forearmhandlength"]]) / 10.0,
                    "wrist_circumference_cm": float(row[columns["wristcircumference"]]) / 10.0,
                }
            except (TypeError, ValueError):
                continue
            values = [weight, *measurements_cm.values()]
            if any(not np.isfinite(value) for value in values):
                continue
            weight = weight / 10.0 if weight > 300 else weight
            if not 30 <= weight <= 300 or not 100 <= measurements_cm["stature_cm"] <= 230:
                continue
            records.append({
                "sex": sex,
                "age": int(row[age_column]) if age_column is not None and pd.notna(row[age_column]) else None,
                "body_weight_kg": weight,
                **measurements_cm,
            })
    if not records:
        raise ValueError("No valid ANSUR II measurement rows were found.")
    return records


def _sample_fallback(count: int, rng: np.random.Generator) -> list[dict]:
    records = []
    for sex in ("Male", "Female"):
        sex_count = count // 2 + (count % 2 if sex == "Male" else 0)
        distribution = FALLBACK_DISTRIBUTIONS[sex]
        means = np.asarray(distribution["means"], dtype=float)
        sds = np.asarray(distribution["sds"], dtype=float)
        draws = rng.multivariate_normal(
            np.zeros(len(means)), FALLBACK_CORRELATION, size=sex_count
        )
        samples = means + draws * sds
        lower = np.array([130, 35, 35, 24, 34, 12], dtype=float)
        upper = np.array([210, 180, 85, 55, 62, 25], dtype=float)
        samples = np.clip(samples, lower, upper)
        for values in samples:
            record = {
                name: float(value)
                for name, value in zip(ANTHROPOMETRY_COLUMNS, values)
            }
            record.update({
                "sex": sex,
                "age": None,
            })
            records.append(record)
    return records


def _make_cases(records: list[dict], rng: np.random.Generator) -> list[dict]:
    cases = []
    for record in records:
        goal = str(rng.choice(GOAL_DISTRIBUTION, p=GOAL_PROBABILITIES))
        cognition = str(rng.choice(
            ("Independent", "Requires cueing", "Limited"), p=(0.78, 0.16, 0.06)
        ))
        balance_means = {
            "No safe ambulation": 12,
            "Household": 28,
            "Limited community": 34,
            "Community": 43,
            "High activity": 49,
        }
        age = record["age"] or int(rng.integers(25, 81))
        amputation_level = str(rng.choice(("Transtibial", "Transfemoral")))
        comorbidity_count = int(rng.choice((0, 1, 2, 3), p=(0.42, 0.34, 0.18, 0.06)))
        cases.append({
            "age": age,
            "sex": record["sex"],
            "amputation_level": amputation_level,
            "ambulatory_goal": goal,
            "home_distance_m": max(
                0.0, float(rng.normal(DISTANCE_BY_GOAL[goal], max(20, DISTANCE_BY_GOAL[goal] * 0.18)))
            ),
            "body_weight_kg": record["body_weight_kg"],
            "balance_score": int(np.clip(rng.normal(balance_means[goal], 5), 0, 56)),
            "cognition": cognition,
            "transfemoral_residual_length_cm": (
                float(np.clip(rng.normal(record["stature_cm"] * 0.105, 2.5), 8, 32))
                if amputation_level == "Transfemoral" else 0.0
            ),
            "comorbidity_count": comorbidity_count,
            **{name: record[name] for name in ANTHROPOMETRY_COLUMNS if name != "body_weight_kg"},
            "k_level": GOAL_TO_LEVEL[goal],
            "anthropometry_source": (
                "ANSUR II measured row" if record.get("source") == "raw"
                else "ANSUR II published-summary fallback sample"
            ),
            "label_method": "simulated functional goal mapped by CMS/VA-DoD educational rule",
        })
    return cases


def build_dataset(
    output_path: Path = OUTPUT,
    fallback_count: int = 1200,
    seed: int = 2025,
) -> tuple[int, str]:
    rng = np.random.default_rng(seed)
    sources = _read_ansur_sources()
    if sources:
        raw_records = _raw_anthropometry(sources)
        for record in raw_records:
            record["source"] = "raw"
        data_source = "raw ANSUR II CSV"
        records = raw_records
    else:
        records = _sample_fallback(fallback_count, rng)
        data_source = "published-summary fallback"
    cases = _make_cases(records, rng)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(cases)
    return len(cases), data_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fallback-count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.fallback_count < 1:
        parser.error("--fallback-count must be positive")
    count, source = build_dataset(args.output, args.fallback_count, args.seed)
    print(f"Wrote {count} rule-labeled training cases to {args.output} using {source}.")
    print("Training K-Levels are simulated labels, not observed clinical outcomes.")


if __name__ == "__main__":
    main()
