# Prosthetic CDSS CAD

A Streamlit decision-support prototype for lower-limb mobility-level screening,
cross-domain component guidance, and parametric concept CAD.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/build_ansur_dataset.py
streamlit run app.py
```

The dataset-building step is reproducible with `--seed 2025`. It writes
`data/training_cases.csv` from raw ANSUR II CSVs, when available, or uses the
documented published-summary fallback otherwise.

## Data pipeline and model limitations

The optional raw input files are `data/ansur2_male.csv` and
`data/ansur2_female.csv`, or one combined `data/ansur2.csv`. The script reads
the ANSUR II measurement columns `weightkg`, `stature`, `thighcircumference`,
`calfcircumference`, `forearmhandlength`, and `wristcircumference`. ANSUR
measurements (except `weightkg`) are stored in millimeters in the source files
and converted to centimeters by the pipeline.

When raw files are absent, the generator samples sex-specific means and standard
deviations approximated from published ANSUR II summary distributions and a
positive-definite correlation model for stature, weight, and limb dimensions.
These fallback values are explicitly a reproducible approximation, not a
reproduction of person-level ANSUR records. Raw measurements are preferred.

ANSUR II is an anthropometric survey, not a study of prosthesis users. It
contains no clinical mobility, amputation, prescription, or treatment outcome
labels. Age when unavailable, amputation level, functional profile, comorbidity
count, and balance/cognition inputs in generated rows are simulated. The K-Level
target is generated from the explicit functional-goal mapping in
`data/clinical_rules.json`; it is not an observed outcome. The Random Forest is
trained on this mixed measured/simulated dataset for software demonstration
only. Its scores are not calibrated and it does not override the transparent
rule mapping.

## Lower-limb rule mapping

The functional mobility-potential selector maps directly to K0–K4 in
`data/clinical_rules.json`: no safe ambulation, household/fixed cadence,
limited community/low barriers, variable-cadence community ambulation, and
high-impact/athletic demand. Foot and knee component considerations are
summarized alongside each level. Balance, cognition, anthropometry, and
comorbidity flags provide context; they do not independently establish a
coverage level. Diabetes, neuropathy, poor wound healing, and impaired hand
dexterity trigger suspension/liner review prompts with explanatory rationale.
The user-entered functional profile remains the rule-based level; the Random
Forest output is displayed only as a secondary, unvalidated comparison.

## Source references

- **Anthropometry:** [ANSUR II Anthropometric Survey — Penn State OPEN Design Lab](https://openlab.psu.edu/ansur/).
  Supports body-proportion context only.
- **Lower-limb policy:** [CMS Medicare LCD L33787 — Lower Limb Prostheses](https://www.cms.gov/medicare-coverage-database/view/lcd.aspx?lcdid=33787)
  and [Policy Article A52496](https://www.cms.gov/medicare-coverage-database/view/article.aspx?articleId=52496).
  Verify the effective version and applicable Medicare Administrative Contractor.
- **Clinical practice guidance:** [VA/DoD Clinical Practice Guideline for Rehabilitation of Individuals with Lower Limb Amputation (2025)](https://www.healthquality.va.gov/guidelines/Rehab/amp/).
  The app presents a compact educational summary, not the complete guideline.
- **Residual-limb geometry context:** [Dryad Residual Limb 3D Scan Dataset, DOI 10.5061/dryad.37pvmcvsm](https://doi.org/10.5061/dryad.37pvmcvsm).
  This source is cited for context but is not currently used to fit the generated mesh.
- **Transfemoral biomechanics context:** [Figshare search for the transfemoral biomechanics dataset](https://figshare.com/search?q=transfemoral%20biomechanics).
  The prototype does not treat the search results as a validated patient-specific load factor; identify and review a specific dataset/version before research use.

## Validation and safety

This project is **not a medical device**, is not clinically validated, and is
not approved for diagnosis or patient care. It does not establish a Medicare
coverage determination, insurer eligibility, a prescription, implant choice,
or structural safety. All generated device geometries and load estimates are
illustrative concepts, not for patient-specific fitting, fabrication, or
implantation. A licensed prosthetist/orthotist, physician, and qualified
engineer must independently assess patient needs, current policy, materials,
fit, biomechanics, and structural performance.
