"""Patient data structures and validation."""

from dataclasses import asdict, dataclass
from typing import List


@dataclass
class PatientProfile:
    age: int
    sex: str
    amputation_level: str
    ambulatory_goal: str
    home_distance_m: float
    body_weight_kg: float
    balance_score: float
    cognition: str
    transfemoral_residual_length_cm: float = 0.0
    comorbidities: List[str] | None = None
    stature_cm: float | None = None
    thigh_circumference_cm: float | None = None
    calf_circumference_cm: float | None = None
    forearm_hand_length_cm: float | None = None
    wrist_circumference_cm: float | None = None

    def __post_init__(self) -> None:
        if not 18 <= self.age <= 100:
            raise ValueError("Age must be between 18 and 100.")
        if self.sex not in {"Male", "Female", "Other"}:
            raise ValueError("Sex must be Male, Female, or Other.")
        if self.amputation_level not in {"Transtibial", "Transfemoral", "Other"}:
            raise ValueError("Unsupported amputation level.")
        if self.ambulatory_goal not in {
            "No safe ambulation", "Household", "Limited community", "Community", "High activity"
        }:
            raise ValueError("Unsupported ambulatory goal.")
        if not 0 <= self.home_distance_m <= 5000:
            raise ValueError("Home walking distance must be between 0 and 5000 m.")
        if not 30 <= self.body_weight_kg <= 300:
            raise ValueError("Body weight must be between 30 and 300 kg.")
        if not 0 <= self.balance_score <= 56:
            raise ValueError("Balance score must be between 0 and 56.")
        if self.cognition not in {"Independent", "Requires cueing", "Limited"}:
            raise ValueError("Unsupported cognition level.")
        self.comorbidities = self.comorbidities or []
        reference = {
            "Male": (175.6, 59.0, 39.0, 49.0, 17.8),
            "Female": (162.8, 56.5, 36.8, 44.5, 16.3),
            "Other": (169.2, 57.8, 37.9, 46.8, 17.0),
        }[self.sex]
        fields = (
            "stature_cm",
            "thigh_circumference_cm",
            "calf_circumference_cm",
            "forearm_hand_length_cm",
            "wrist_circumference_cm",
        )
        ranges = ((100, 220), (30, 90), (20, 60), (30, 65), (10, 30))
        for field, default, limits in zip(fields, reference, ranges):
            value = getattr(self, field)
            if value is None:
                value = default
                setattr(self, field, value)
            if not limits[0] <= value <= limits[1]:
                raise ValueError(f"{field.replace('_', ' ').title()} must be between {limits[0]} and {limits[1]} cm.")

    def to_dict(self) -> dict:
        return asdict(self)
