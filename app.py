import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.cad_generator import generate_device_model, generate_model, mesh_for_plotly
from src.cdss_engine import CDSSEngine
from src.explainability import create_waterfall
from src.report_builder import build_markdown, save_pdf
from src.schemas import PatientProfile


DOMAINS = [
    "Lower-Limb Prosthetics",
    "Upper-Limb Prosthetics",
    "Orthotics / Braces",
    "Internal Orthopedic Implants",
]
DEVICE_TYPES = {
    "Lower-Limb Prosthetics": ["Transfemoral", "Transtibial"],
    "Upper-Limb Prosthetics": ["Transradial / Below-Elbow", "Partial Finger"],
    "Orthotics / Braces": ["Wrist-Hand Orthosis", "Ankle-Foot Orthosis"],
    "Internal Orthopedic Implants": ["Total Hip Femoral Stem", "Cranial Plate"],
}

st.set_page_config(page_title="Anatomical Device CDSS", page_icon="🦿", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1180px;}
    [data-testid="stMetric"] {border: 1px solid #dbe4ea; border-radius: 10px; padding: 12px;}
    .notice {background:#fff7ed;border-left:4px solid #ea580c;padding:12px;border-radius:6px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Anatomical Device Decision Support & Concept CAD")
st.caption("Research and education prototype — not for clinical use")
st.warning(
    "This prototype provides unvalidated, illustrative recommendations and geometry. "
    "It is not a medical device and cannot establish patient-specific treatment, implant "
    "selection, structural safety, or insurance eligibility."
)
with st.expander("Data Sources & Validation"):
    st.markdown(
        """
        **Anthropometry**
        - [ANSUR II Anthropometric Survey — Penn State OPEN Design Lab](https://openlab.psu.edu/ansur/):
          population body measurements used for proportion context, not amputee outcomes.
        - [Dryad residual-limb 3D scan dataset, DOI 10.5061/dryad.37pvmcvsm](https://doi.org/10.5061/dryad.37pvmcvsm):
          a separate residual-limb geometry source; not currently used to fit this prototype's mesh.
        - [Figshare transfemoral biomechanics dataset search](https://figshare.com/search?q=transfemoral%20biomechanics):
          reference for load-context research; dataset-specific loading values are not applied as validated factors here.

        **Clinical rules**
        - [CMS LCD L33787 — Lower Limb Prostheses](https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=33787)
          and [Policy Article A52496](https://www.cms.gov/medicare-coverage-database/view/article.aspx?articleId=52496).
        - [VA/DoD Lower Limb Amputation Clinical Practice Guideline (2025)](https://www.healthquality.va.gov/guidelines/Rehab/amp/).

        **Validation and limitations**
        - Run `python scripts/build_ansur_dataset.py` to use raw `data/ansur2_male.csv` /
          `data/ansur2_female.csv` or combined `data/ansur2.csv`; absent raw files, the script
          creates a reproducible fallback sample from approximate published anthropometric
          summary statistics with correlated body measurements.
        - ANSUR II has no prosthesis, functional mobility, K-Level, or treatment outcome labels.
          Functional fields and K-Level labels in `training_cases.csv` are simulated and rule-derived,
          not measured clinical evidence. The Random Forest is not clinically validated or calibrated.
        - Verify the currently effective LCD and local Medicare Administrative Contractor policy.
          All clinical classifications and component choices require qualified professional review.
        """
    )


@st.cache_resource
def get_engine() -> CDSSEngine:
    return CDSSEngine()


def _upper_recommendation(device_type: str, goal: str, control: str) -> dict:
    if device_type == "Transradial / Below-Elbow":
        terminal = {
            "Fine Pinch": "Multi-articulating myoelectric hand concept",
            "Heavy Grip": "Body-powered hook / high-grip terminal-device concept",
            "Cosmetic": "Cosmetic glove and passive hand concept",
        }[goal]
        suspension = {
            "Body-Powered": "Harness-suspended total-contact forearm socket",
            "Myoelectric": "Total-contact socket with electrode interface and suction/liner suspension",
            "Passive": "Cuff or total-contact passive forearm socket",
        }[control]
    else:
        terminal = {
            "Fine Pinch": "Opposition-oriented partial-hand pinch aid",
            "Heavy Grip": "Load-sharing partial-hand grip attachment concept",
            "Cosmetic": "Cosmetic partial-finger prosthesis concept",
        }[goal]
        suspension = "Custom partial-hand sleeve or socket with residual-digit clearance"
    return {
        "confidence": "Rule-based, not clinically validated",
        "components": {
            "Terminal device": terminal,
            "Control system": control,
            "Suspension": suspension,
        },
        "rationale": [
            f"Functional goal selected: {goal}.",
            f"Control preference selected: {control}.",
            "Selection is a concept-level mapping and does not assess residual-limb condition, training, or device-specific candidacy.",
        ],
    }


def _orthotic_recommendation(device_type: str, indication: str, rigidity: str) -> dict:
    if device_type == "Wrist-Hand Orthosis":
        style = {
            "Immobilization": "Contoured wrist-hand immobilization splint",
            "Foot Drop": "Wrist-hand orthosis is not matched to foot-drop indication; clinician review required",
            "Arthritis/Pain": "Wrist-hand resting / functional support orthosis",
        }[indication]
    else:
        style = {
            "Immobilization": "Ankle-foot immobilization orthosis",
            "Foot Drop": "Posterior-leaf-spring or hinged AFO concept",
            "Arthritis/Pain": "Accommodative ankle-foot support orthosis",
        }[indication]
    material = {
        "Flexible": "Low-temperature thermoplastic",
        "Semi-rigid": "Thermoplastic with optional composite reinforcement",
        "Rigid": "Rigid polypropylene or carbon-fiber composite (clinical selection required)",
    }[rigidity]
    return {
        "confidence": "Rule-based, not clinically validated",
        "components": {
            "Brace style": style,
            "Material": material,
            "Padding": "Skin-compatible, multi-density foam at pressure-sensitive interfaces",
        },
        "rationale": [
            f"Indication selected: {indication}.",
            f"Rigidity preference selected: {rigidity}.",
            "Fit, skin tolerance, joint alignment, and contraindications require clinician assessment.",
        ],
    }


def _implant_recommendation(device_type: str, bone_quality: str, activity: str) -> dict:
    if device_type == "Total Hip Femoral Stem":
        implant_class = "Tapered femoral stem concept"
        material = "Ti-6Al-4V alloy concept"
        fixation = (
            "Cemented fixation concept for reduced bone quality"
            if bone_quality != "Normal"
            else "Porous-coated press-fit fixation concept"
        )
    else:
        implant_class = "Patient-matched cranial reconstruction plate concept"
        material = "PEEK concept" if bone_quality != "Normal" else "Titanium alloy concept"
        fixation = "Perimeter screw-fixation concept; screw placement and count require surgical planning"
    return {
        "confidence": "Illustrative mapping; not a surgical recommendation",
        "components": {
            "Implant class": implant_class,
            "Material concept": material,
            "Fixation concept": fixation,
            "Activity demand": activity,
        },
        "rationale": [
            f"Bone quality selected: {bone_quality}.",
            f"Activity demand selected: {activity}.",
            "Implant indications, sizing, materials, and fixation require specialist evaluation and validated device-specific planning.",
        ],
    }


def _render_cad(cad: dict, device_type: str) -> None:
    st.divider()
    st.subheader("Parametric 3D concept")
    left, right = st.columns([0.75, 1.25])
    with left:
        st.write(
            f"**Bounding dimensions:** {cad['dimensions']['width_mm']} × "
            f"{cad['dimensions']['depth_mm']} × {cad['dimensions']['height_mm']} mm"
        )
        if "wall_thickness_mm" in cad:
            st.write(f"**Socket wall thickness:** {cad['wall_thickness_mm']:.2f} mm")
        st.write(f"**Geometry builder:** {cad['generator']}")
        st.caption(cad["disclaimer"])
        estimate = cad["structural_estimate"]
        st.markdown("**Illustrative structural estimate**")
        st.metric("Nominal load/strength ratio", f"{estimate['safety_factor']:.2f}×")
        st.caption(
            f"Estimated load: {estimate['estimated_load_n']:.1f} N; "
            f"estimated stress: {estimate['estimated_stress_mpa']:.3f} MPa; "
            f"assumed material strength: {estimate['assumed_material_strength_mpa']:.1f} MPa. "
            f"{estimate['method']}"
        )
        st.warning(
            "This simplified estimate is not a structural qualification or safety claim. "
            "No geometry here is validated for clinical use, implantation, or fabrication."
        )
    with right:
        mesh = mesh_for_plotly(cad["stl_path"])
        figure = go.Figure(data=[go.Mesh3d(
            **mesh,
            color="#60a5fa",
            flatshading=True,
            opacity=1,
            hoverinfo="skip",
            name=device_type,
        )])
        figure.update_layout(
            title=f"Interactive {device_type} mesh",
            height=500,
            margin=dict(l=0, r=0, t=40, b=0),
            scene=dict(
                aspectmode="data",
                xaxis_title="X (mm)",
                yaxis_title="Y (mm)",
                zaxis_title="Z (mm)",
            ),
        )
        st.plotly_chart(figure, use_container_width=True)
    download_col1, download_col2 = st.columns(2)
    download_col1.download_button(
        "Download STL",
        cad["stl_path"].read_bytes(),
        file_name=cad["stl_path"].name,
        mime="model/stl",
        use_container_width=True,
    )
    download_col2.download_button(
        "Download STEP",
        cad["step_path"].read_bytes(),
        file_name=cad["step_path"].name,
        mime="application/step",
        use_container_width=True,
    )


with st.sidebar:
    st.header("Anatomical profile")
    domain = st.selectbox("Anatomical Domain", DOMAINS)
    device_type = st.selectbox("Device / anatomy", DEVICE_TYPES[domain])
    input_parameters = {}
    cad_parameters = {}
    patient = None

    if domain == "Lower-Limb Prosthetics":
        st.subheader("Patient profile")
        age = st.slider("Age", 18, 100, 68, key="lower_age")
        sex = st.selectbox("Sex", ["Male", "Female", "Other"], key="lower_sex")
        residual_length = st.number_input(
            "Residual limb length (cm)", 0.0, 50.0, 15.0, 0.5,
            disabled=device_type != "Transfemoral", key="lower_residual",
        )
        ambulatory_goal = st.selectbox(
            "Functional mobility potential",
            ["No safe ambulation", "Household", "Limited community", "Community", "High activity"],
            index=3,
            key="lower_goal",
        )
        home_distance = st.slider("Typical walking goal (m)", 0, 5000, 800, 50, key="lower_distance")
        body_weight = st.number_input("Body weight (kg)", 30.0, 300.0, 82.0, 0.5, key="lower_weight")
        balance_score = st.slider("Balance score", 0, 56, 38, key="lower_balance")
        cognition = st.selectbox("Cognition", ["Independent", "Requires cueing", "Limited"], key="lower_cognition")
        comorbidities = st.multiselect(
            "Comorbidities",
            ["Diabetes", "Neuropathy", "Poor wound healing", "Impaired hand dexterity",
             "Cardiac disease", "Pulmonary disease", "Visual impairment", "Prior contralateral amputation"],
            key="lower_comorbidities",
        )
        cad_suspension_mode = st.selectbox(
            "Suspension for concept geometry",
            ["Pin-Lock", "Suction/Vacuum"],
            help="Geometry selection only; not a clinical recommendation or prescription.",
        )
        st.caption("Use the clinician-reviewed interface choice when making a patient-specific design.")
        reference_anthro = {
            "Male": (175.6, 59.0, 39.0, 49.0, 17.8),
            "Female": (162.8, 56.5, 36.8, 44.5, 16.3),
            "Other": (169.2, 57.8, 37.9, 46.8, 17.0),
        }[sex]
        with st.expander("Anthropometry (optional; edit if measured)"):
            st.caption("Defaults are approximate population reference values, not patient measurements.")
            stature = st.number_input("Stature (cm)", 100.0, 220.0, reference_anthro[0], 0.5)
            thigh_circumference = st.number_input(
                "Thigh circumference (cm)", 30.0, 90.0, reference_anthro[1], 0.5
            )
            calf_circumference = st.number_input(
                "Calf circumference (cm)", 20.0, 60.0, reference_anthro[2], 0.5
            )
            forearm_hand_length = st.number_input(
                "Forearm-hand length (cm)", 30.0, 65.0, reference_anthro[3], 0.5
            )
            wrist_circumference = st.number_input(
                "Wrist circumference (cm)", 10.0, 30.0, reference_anthro[4], 0.5
            )
        add_relief = st.checkbox(
            "Fibular Head / Tibial Crest Relief",
            value=False,
            help="Adds illustrative outward relief features to the socket concept.",
        )
        input_parameters = {
            "age": age, "sex": sex, "device_type": device_type,
            "residual_length_cm": residual_length, "ambulatory_goal": ambulatory_goal,
            "walking_goal_m": home_distance, "body_weight_kg": body_weight,
            "balance_score": balance_score, "cognition": cognition,
            "comorbidities": ", ".join(comorbidities) or "None reported",
            "fibular_tibial_relief": add_relief,
            "stature_cm": stature,
            "thigh_circumference_cm": thigh_circumference,
            "calf_circumference_cm": calf_circumference,
            "forearm_hand_length_cm": forearm_hand_length,
            "wrist_circumference_cm": wrist_circumference,
            "cad_suspension_mode": cad_suspension_mode,
        }
        patient = PatientProfile(
            age=age,
            sex=sex,
            amputation_level=device_type,
            ambulatory_goal=ambulatory_goal,
            home_distance_m=float(home_distance),
            body_weight_kg=float(body_weight),
            balance_score=float(balance_score),
            cognition=cognition,
            transfemoral_residual_length_cm=float(residual_length),
            comorbidities=comorbidities,
            stature_cm=stature,
            thigh_circumference_cm=thigh_circumference,
            calf_circumference_cm=calf_circumference,
            forearm_hand_length_cm=forearm_hand_length,
            wrist_circumference_cm=wrist_circumference,
        )
    elif domain == "Upper-Limb Prosthetics":
        goal = st.selectbox("Functional goal", ["Fine Pinch", "Heavy Grip", "Cosmetic"])
        control = st.selectbox("Control type", ["Body-Powered", "Myoelectric", "Passive"])
        cad_parameters = {"wall_thickness_mm": 4.0, "material": "Thermoplastic"}
        if device_type == "Transradial / Below-Elbow":
            cad_parameters["forearm_length_mm"] = st.number_input(
                "Forearm length (mm)", 80.0, 400.0, 240.0, 5.0
            )
            cad_parameters["forearm_diameter_mm"] = st.number_input(
                "Forearm diameter (mm)", 35.0, 140.0, 75.0, 1.0
            )
        else:
            cad_parameters["finger_length_mm"] = st.number_input(
                "Residual finger / sleeve length (mm)", 15.0, 100.0, 55.0, 1.0
            )
            cad_parameters["finger_diameter_mm"] = st.number_input(
                "Finger diameter (mm)", 8.0, 35.0, 18.0, 0.5
            )
        input_parameters.update({"functional_goal": goal, "control_type": control})
        input_parameters.update(cad_parameters)
    elif domain == "Orthotics / Braces":
        indication = st.selectbox("Clinical indication", ["Immobilization", "Foot Drop", "Arthritis/Pain"])
        rigidity = st.selectbox("Rigidity level", ["Flexible", "Semi-rigid", "Rigid"])
        cad_parameters = {
            "rigidity": rigidity,
            "activity_demand": "Moderate",
            "material": "Polypropylene" if rigidity == "Rigid" else "Thermoplastic",
            "wall_thickness_mm": 4.0,
        }
        if device_type == "Wrist-Hand Orthosis":
            cad_parameters["wrist_circumference_mm"] = st.number_input(
                "Wrist circumference (mm)", 100.0, 300.0, 170.0, 2.0
            )
            cad_parameters["limb_length_mm"] = st.number_input(
                "Splint length (mm)", 80.0, 300.0, 180.0, 5.0
            )
        else:
            cad_parameters["foot_length_mm"] = st.number_input(
                "Foot length (mm)", 150.0, 350.0, 260.0, 5.0
            )
            cad_parameters["ankle_height_mm"] = st.number_input(
                "AFO height (mm)", 100.0, 500.0, 300.0, 5.0
            )
            cad_parameters["limb_width_mm"] = st.number_input(
                "Limb width (mm)", 50.0, 160.0, 90.0, 2.0
            )
        input_parameters.update({"clinical_indication": indication, **cad_parameters})
    else:
        bone_quality = st.selectbox("Bone quality", ["Normal", "Osteopenic", "Osteoporotic"])
        activity = st.selectbox("Activity demand", ["Low", "Moderate", "High"])
        cad_parameters = {"activity_demand": activity, "material": "Ti-6Al-4V"}
        if device_type == "Total Hip Femoral Stem":
            cad_parameters["canal_diameter_mm"] = st.number_input(
                "Femoral canal diameter (mm)", 8.0, 30.0, 14.0, 0.5
            )
            cad_parameters["stem_length_mm"] = st.number_input(
                "Stem length (mm)", 80.0, 220.0, 150.0, 5.0
            )
        else:
            cad_parameters["defect_width_mm"] = st.number_input(
                "Defect width (mm)", 10.0, 150.0, 60.0, 2.0
            )
            cad_parameters["defect_length_mm"] = st.number_input(
                "Defect length (mm)", 10.0, 200.0, 80.0, 2.0
            )
            cad_parameters["plate_thickness_mm"] = st.number_input(
                "Plate thickness (mm)", 1.0, 10.0, 3.0, 0.5
            )
            cad_parameters["screw_count"] = st.slider("Concept perimeter hole count", 3, 12, 6)
            cad_parameters["material"] = "PEEK" if bone_quality != "Normal" else "Ti-6Al-4V"
        input_parameters.update({"bone_quality": bone_quality, **cad_parameters})
        input_parameters["activity_demand"] = activity

    run = st.button("Generate recommendation & 3D concept", type="primary", use_container_width=True)

if "active_result" not in st.session_state:
    st.session_state.active_result = None

if run:
    if domain == "Lower-Limb Prosthetics":
        recommendation = get_engine().recommend(patient)
        input_parameters.update({
            "ambulatory_goal": patient.ambulatory_goal,
            "walking_goal_m": patient.home_distance_m,
        })
    elif domain == "Upper-Limb Prosthetics":
        recommendation = _upper_recommendation(
            device_type, input_parameters["functional_goal"], input_parameters["control_type"]
        )
    elif domain == "Orthotics / Braces":
        recommendation = _orthotic_recommendation(
            device_type, input_parameters["clinical_indication"], input_parameters["rigidity"]
        )
    else:
        recommendation = _implant_recommendation(
            device_type, input_parameters["bone_quality"], input_parameters["activity_demand"]
        )
    st.session_state.active_result = {
        "domain": domain,
        "device_type": device_type,
        "recommendation": recommendation,
        "patient": patient,
        "parameters": input_parameters,
        "cad_parameters": cad_parameters,
    }

result = st.session_state.active_result
if result and result["domain"] == domain and result["device_type"] == device_type:
    recommendation = result["recommendation"]
    patient = result["patient"]
    st.subheader(f"{domain} — {device_type}")
    if domain == "Lower-Limb Prosthetics":
        col1, col2, col3 = st.columns(3)
        col1.metric("Recommended K-Level", recommendation["k_level"])
        col2.metric("Unvalidated model score", f"{recommendation['confidence']:.0%}")
        col3.metric("Rule / model comparison", f"{recommendation['rule_level']} / {recommendation['ml_level']}")
        st.caption(
            "Training anthropometry: "
            + ", ".join(recommendation["training_anthropometry_sources"])
            + ". The generated K-Level labels are rule-derived demonstrations, not clinical outcomes."
        )
        left, right = st.columns([1.15, 0.85])
        with left:
            st.subheader("Component guidance")
            for name, value in recommendation["components"].items():
                st.markdown(f"**{name.replace('_', ' ').title()}:** {value}")
            st.subheader("Rationale")
            for item in recommendation["rationale"]:
                st.markdown(f"- {item}")
        with right:
            st.plotly_chart(
                create_waterfall(patient.to_dict(), recommendation["ml_probabilities"]),
                use_container_width=True,
            )
        if recommendation["k_level"] == "K0":
            st.info("K0 indicates no potential to ambulate safely under the selected functional profile; no prosthetic socket concept is generated.")
            cad = None
        else:
            cad = generate_model(
                ROOT / "exports",
                recommendation["k_level"],
                patient.transfemoral_residual_length_cm,
                patient.amputation_level,
                patient.body_weight_kg,
                result["parameters"]["cad_suspension_mode"],
                add_relief=result["parameters"]["fibular_tibial_relief"],
            )
    else:
        col1, col2 = st.columns(2)
        col1.metric("Recommendation status", recommendation["confidence"])
        col2.metric("Concept device", device_type)
        st.subheader("Domain-specific recommendation")
        for name, value in recommendation["components"].items():
            st.markdown(f"**{name}:** {value}")
        st.subheader("Rationale")
        for item in recommendation["rationale"]:
            st.markdown(f"- {item}")
        cad = generate_device_model(
            ROOT / "exports", domain, device_type, result["cad_parameters"]
        )

    if cad:
        _render_cad(cad, device_type)

    st.divider()
    st.subheader("Export specification")
    markdown = build_markdown(
        patient if patient is not None else result["parameters"],
        recommendation,
        domain=domain,
        device_type=device_type,
        parameters=result["parameters"],
        cad=cad,
    )
    st.download_button(
        "Download Markdown",
        markdown,
        file_name="device_specification.md",
        mime="text/markdown",
    )
    pdf_path = ROOT / "exports" / "device_specification.pdf"
    if save_pdf(markdown, pdf_path):
        st.download_button(
            "Download PDF",
            pdf_path.read_bytes(),
            file_name="device_specification.pdf",
            mime="application/pdf",
        )
else:
    st.markdown(
        '<div class="notice"><b>Select an anatomical domain and enter design inputs.</b> '
        "This prototype generates educational recommendations and concept geometry only; "
        "it is not validated for patient care or manufacturing.</div>",
        unsafe_allow_html=True,
    )
