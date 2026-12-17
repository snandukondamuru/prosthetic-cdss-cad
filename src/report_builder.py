"""Generate Markdown and PDF device specification sheets."""

from datetime import datetime
from pathlib import Path


def build_markdown(
    patient,
    recommendation: dict,
    domain: str = "Lower-Limb Prosthetics",
    device_type: str | None = None,
    parameters: dict | None = None,
    cad: dict | None = None,
) -> str:
    if hasattr(patient, "to_dict"):
        profile = patient.to_dict()
    elif isinstance(patient, dict):
        profile = patient
    else:
        profile = {}
    title = f"{domain} Specification Sheet"
    lines = [
        f"# {title}",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Domain and device",
        f"- **Anatomical domain:** {domain}",
        f"- **Device:** {device_type or profile.get('amputation_level', 'Not specified')}",
        "",
        "## Recommendation",
    ]
    if "k_level" in recommendation:
        lines.extend([
            f"- **Recommended Medicare K-Level:** {recommendation['k_level']}",
            f"- **Unvalidated model score (not calibrated):** {recommendation['confidence']:.0%}",
            f"- **Rule level:** {recommendation['rule_level']}",
            f"- **ML level:** {recommendation['ml_level']}",
        ])
    else:
        lines.extend(f"- **{name.replace('_', ' ').title()}:** {value}" for name, value in recommendation.items() if name not in {"components", "rationale"})
    lines.extend(["", "## Profile and design inputs"])
    inputs = parameters if parameters is not None else profile
    for name, value in inputs.items():
        if isinstance(value, float):
            value = f"{value:g}"
        lines.append(f"- **{name.replace('_', ' ').title()}:** {value}")
    lines.extend(["", "## Component guidance"])
    for name, value in recommendation.get("components", {}).items():
        lines.append(f"- **{name.replace('_', ' ').title()}:** {value}")
    lines.extend(["", "## Rationale"])
    lines.extend(f"- {item}" for item in recommendation.get("rationale", []))
    if cad:
        lines.extend(["", "## Concept geometry"])
        lines.append(
            "- **Bounding dimensions (mm):** "
            f"{cad['dimensions']['width_mm']} × {cad['dimensions']['depth_mm']} × "
            f"{cad['dimensions']['height_mm']}"
        )
        if "wall_thickness_mm" in cad:
            lines.append(f"- **Wall thickness:** {cad['wall_thickness_mm']} mm")
        lines.append(f"- **Geometry generator:** {cad['generator']}")
        estimate = cad["structural_estimate"]
        lines.extend([
            "",
            "## Illustrative structural estimate (not a safety qualification)",
            f"- Estimated load: {estimate['estimated_load_n']:.1f} N",
            f"- Estimated stress: {estimate['estimated_stress_mpa']:.3f} MPa",
            f"- Assumed material strength: {estimate['assumed_material_strength_mpa']:.1f} MPa",
            f"- Nominal ratio: {estimate['safety_factor']:.2f}",
            f"- Method limitations: {estimate['method']}",
        ])
        lines.append(f"- Geometry notice: {cad['disclaimer']}")
    lines.extend([
        "",
        "## Safety notice",
        "This tool is a decision-support prototype for research and education. It is not a medical device, "
        "does not diagnose disease, and does not replace evaluation by a licensed clinician or qualified "
        "prosthetist/orthotist. Recommendations and structural estimates are illustrative, unvalidated, "
        "and must not be used to prescribe, fabricate, implant, or establish insurance coverage. "
        "All patient-specific designs require appropriate clinical assessment, engineering analysis, "
        "material/process validation, and professional review.",
    ])
    citations = recommendation.get("source_citations")
    if citations:
        cms = citations["cms_lcd"]
        va_dod = citations["va_dod_cpg"]
        lines.extend([
            "",
            "## Data sources and validation",
            f"- {cms['title']}: {cms['url']}",
            f"- {cms['policy_article']}: {cms['policy_article_url']}",
            f"- {va_dod['title']}: {va_dod['url']}",
            f"- Model limitation: {recommendation.get('training_data_notice', 'Model is not clinically validated.')}",
            f"- Anthropometry in the training file: {', '.join(recommendation.get('training_anthropometry_sources', ['source metadata unavailable']))}.",
            f"- Interpretation: {citations['interpretation_note']}",
        ])
    return "\n".join(lines) + "\n"


def save_pdf(markdown_text: str, output_path: Path) -> bool:
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
        document = SimpleDocTemplate(str(output_path), pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        for block in markdown_text.split("\n\n"):
            text = block.replace("**", "").replace("# ", "").replace("- ", "")
            if text.strip():
                story.append(Paragraph(text.replace("\n", "<br/>"), styles["BodyText"]))
                story.append(Spacer(1, 8))
        document.build(story)
        return True
    except Exception:
        return False
