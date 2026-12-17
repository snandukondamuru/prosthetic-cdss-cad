"""Hybrid rule and machine-learning recommendation engine."""

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .schemas import PatientProfile


ROOT = Path(__file__).resolve().parents[1]


class CDSSEngine:
    def __init__(self) -> None:
        with (ROOT / "data" / "clinical_rules.json").open(encoding="utf-8") as handle:
            self.rules = json.load(handle)
        training_path = ROOT / "data" / "training_cases.csv"
        if not training_path.exists():
            raise FileNotFoundError(
                "data/training_cases.csv is missing. Run "
                "python scripts/build_ansur_dataset.py to build the rule-labeled demo dataset."
            )
        self.data = pd.read_csv(training_path)
        self.training_anthropometry_sources = sorted(
            self.data["anthropometry_source"].dropna().astype(str).unique()
        )
        self.feature_columns = [
            "age", "sex", "amputation_level", "ambulatory_goal", "home_distance_m",
            "body_weight_kg", "balance_score", "cognition",
            "transfemoral_residual_length_cm", "comorbidity_count",
            "stature_cm", "thigh_circumference_cm", "calf_circumference_cm",
            "forearm_hand_length_cm", "wrist_circumference_cm",
        ]
        categorical = ["sex", "amputation_level", "ambulatory_goal", "cognition"]
        numerical = [column for column in self.feature_columns if column not in categorical]
        encoder = OneHotEncoder(handle_unknown="ignore")
        preprocessor = ColumnTransformer([
            ("categorical", encoder, categorical),
            ("numerical", "passthrough", numerical),
        ])
        self.model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=220, random_state=42, class_weight="balanced", max_depth=8
            )),
        ])
        self.model.fit(self.data[self.feature_columns], self.data["k_level"])

    def rule_k_level(self, patient: PatientProfile) -> str:
        return self.rules["ambulatory_goal_to_k_level"][patient.ambulatory_goal]

    def recommend(self, patient: PatientProfile) -> dict:
        row = {
            "age": patient.age,
            "sex": patient.sex,
            "amputation_level": patient.amputation_level,
            "ambulatory_goal": patient.ambulatory_goal,
            "home_distance_m": patient.home_distance_m,
            "body_weight_kg": patient.body_weight_kg,
            "balance_score": patient.balance_score,
            "cognition": patient.cognition,
            "transfemoral_residual_length_cm": patient.transfemoral_residual_length_cm,
            "comorbidity_count": len(patient.comorbidities),
            "stature_cm": patient.stature_cm,
            "thigh_circumference_cm": patient.thigh_circumference_cm,
            "calf_circumference_cm": patient.calf_circumference_cm,
            "forearm_hand_length_cm": patient.forearm_hand_length_cm,
            "wrist_circumference_cm": patient.wrist_circumference_cm,
        }
        probabilities = self.model.predict_proba(pd.DataFrame([row]))[0]
        classes = list(self.model.named_steps["classifier"].classes_)
        ml_scores = dict(zip(classes, probabilities))
        ml_level = max(ml_scores, key=ml_scores.get)
        rule_level = self.rule_k_level(patient)
        # The explicit functional-ability mapping remains primary; the unvalidated
        # model is shown only as a secondary comparison and cannot change the level.
        final_level = rule_level

        penalty = sum(
            self.rules["comorbidity_penalties"].get(comorbidity, 0)
            for comorbidity in patient.comorbidities
        )
        confidence = max(ml_scores.values()) * (1 - min(penalty, 0.25))

        component_key = final_level
        components = dict(self.rules["component_rules"][component_key])
        adjustments = self.rules["comorbidity_adjustments"]
        skin_risk_flags = adjustments["skin_risk_flags"]
        skin_risk_comorbidities = [
            condition for condition in patient.comorbidities if condition in skin_risk_flags
        ]
        if skin_risk_comorbidities:
            components["suspension"] = adjustments["skin_risk_suspension"]
            components["liner"] = adjustments["skin_risk_liner"]
        if adjustments["dexterity_flag"] in patient.comorbidities:
            components["liner"] = adjustments["dexterity_liner"]
            if skin_risk_comorbidities:
                components["suspension"] = (
                    "Consider a lower-dexterity donning strategy only after clinician assessment "
                    "of skin integrity, perfusion, fit, and tolerance; diagnosis alone does not "
                    "determine pin-lock or elevated-vacuum suitability."
                )
            else:
                components["suspension"] = adjustments["dexterity_suspension"]

        rationale = [
            f"The selected functional mobility potential, “{patient.ambulatory_goal},” maps to {rule_level} in the educational LCD/CPG rule table.",
            f"The demonstration Random Forest suggests {ml_level} ({ml_scores[ml_level]:.0%} model probability); this unvalidated model does not override the functional rule.",
            f"Balance ({patient.balance_score:.0f}/56), cognition ({patient.cognition}), and anthropometry are contextual inputs and do not independently establish a Medicare K-Level.",
        ]
        if patient.comorbidities:
            rationale.append(
                "Comorbidity review flags: "
                + ", ".join(patient.comorbidities)
                + "; recommendations reflect clinician-review prompts, not diagnosis-based prescriptions."
            )
            for condition in patient.comorbidities:
                reason = adjustments.get("rationale", {}).get(condition)
                if reason:
                    rationale.append(f"{condition}: {reason}")

        return {
            "k_level": final_level,
            "confidence": round(max(0.05, min(confidence, 0.99)), 3),
            "rule_level": rule_level,
            "ml_level": ml_level,
            "ml_probabilities": ml_scores,
            "components": components,
            "rationale": rationale,
            "source_citations": self.rules["source_citations"],
            "training_data_notice": self.rules["training_data_notice"],
            "training_anthropometry_sources": self.training_anthropometry_sources,
        }
