"""
generate_synthetic_notes.py
============================
Generates a fully synthetic longitudinal clinical notes dataset for a fictional
East African regional setting. No real patient data is used or referenced.

Outputs:
    synthetic_notes.csv       — Main dataset (UTF-8, sorted by patient_id / note_datetime)
    README_student.txt        — Plain-text summary of the dataset

Usage:
    python scripts/generate_synthetic_notes.py

Configurable:
    NUM_PATIENTS  — number of synthetic patients to generate (default: 8)
    RANDOM_SEED   — fixed seed for reproducibility (default: 42)
    OUTPUT_DIR    — directory for output files (default: ./data)
"""

from __future__ import annotations

import os
import random
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_PATIENTS: int = 10
RANDOM_SEED: int = 99
OUTPUT_DIR: Path = Path(__file__).resolve().parent.parent / "data"

SETTING_LABEL: str = "Fictional East African Region – Lake Kivu District"
DATASET_START: datetime = datetime(2020, 1, 15)
DATASET_END: datetime = datetime(2025, 3, 31)

NOTES_PER_PATIENT_RANGE: tuple[int, int] = (20, 100)
YEARS_SPAN_RANGE: tuple[int, int] = (2, 5)

# ---------------------------------------------------------------------------
# Vocabulary / domain constants
# ---------------------------------------------------------------------------

FACILITIES: list[str] = [
    "Kivulake District Health Centre",
    "Mwangaza Community Clinic",
    "Uzima Rural Health Post",
    "Tumaini Mission Hospital",
    "Mapambano Sub-District Dispensary",
]

ROLES: list[str] = ["nurse", "physician", "social_worker"]

NOTE_CATEGORIES: list[str] = [
    "OPD",
    "Ward_round",
    "Discharge_summary",
    "Community_visit",
    "Social_work",
]

# Weighted distribution for categories
CATEGORY_WEIGHTS: list[float] = [0.35, 0.30, 0.10, 0.15, 0.10]

CONDITIONS: list[str] = [
    "hypertension",
    "type 2 diabetes",
    "HIV/AIDS",
    "asthma",
    "tuberculosis",
    "malaria (recurrent)",
    "chronic kidney disease",
    "heart failure",
    "sickle cell disease",
    "epilepsy",
]

MEDICATIONS: dict[str, list[str]] = {
    "hypertension":             ["amlodipine 5 mg OD", "lisinopril 10 mg OD", "hydrochlorothiazide 25 mg OD"],
    "type 2 diabetes":          ["metformin 500 mg BD", "glibenclamide 5 mg OD", "insulin NPH 10 units nocte"],
    "HIV/AIDS":                 ["tenofovir/lamivudine/dolutegravir (TLD) OD", "cotrimoxazole prophylaxis OD"],
    "asthma":                   ["salbutamol inhaler PRN", "beclomethasone inhaler BD", "prednisolone 30 mg short course"],
    "tuberculosis":             ["isoniazid 300 mg OD", "rifampicin 600 mg OD", "pyrazinamide 1.5 g OD", "ethambutol 800 mg OD"],
    "malaria (recurrent)":      ["artemether-lumefantrine BD x3 days", "sulfadoxine-pyrimethamine prophylaxis"],
    "chronic kidney disease":   ["furosemide 40 mg OD", "calcium carbonate 500 mg TDS", "erythropoietin SC monthly"],
    "heart failure":            ["furosemide 40 mg BD", "carvedilol 6.25 mg BD", "spironolactone 25 mg OD"],
    "sickle cell disease":      ["hydroxycarbamide 500 mg OD", "folic acid 5 mg OD", "penicillin V 250 mg BD"],
    "epilepsy":                 ["phenobarbitone 60 mg nocte", "sodium valproate 200 mg BD", "carbamazepine 100 mg BD"],
}

COMPLAINTS_BY_CONDITION: dict[str, list[str]] = {
    "hypertension":             ["headache", "dizziness", "blurred vision", "palpitations", "neck stiffness"],
    "type 2 diabetes":          ["polyuria", "polydipsia", "fatigue", "blurred vision", "foot numbness"],
    "HIV/AIDS":                 ["weight loss", "persistent cough", "fever", "oral thrush", "night sweats"],
    "asthma":                   ["chest tightness", "wheeze", "shortness of breath on exertion", "nocturnal cough"],
    "tuberculosis":             ["haemoptysis", "productive cough", "drenching night sweats", "weight loss", "chest pain"],
    "malaria (recurrent)":      ["high fever with rigors", "headache", "vomiting", "joint pains", "dark urine"],
    "chronic kidney disease":   ["ankle swelling", "decreased urine output", "pruritus", "nausea", "fatigue"],
    "heart failure":            ["dyspnoea on exertion", "orthopnoea", "ankle oedema", "fatigue", "palpitations"],
    "sickle cell disease":      ["severe bone pain", "swollen joints", "jaundice", "fatigue", "abdominal pain"],
    "epilepsy":                 ["witnessed seizure episode", "postictal confusion", "tongue bite", "urinary incontinence"],
}

SOCIAL_CONTEXTS: list[str] = [
    "lives in a rural homestead approximately 12 km from the nearest health facility",
    "relies on smallholder farming for household income",
    "primary carer for three young children",
    "transportation to clinic is a challenge during the rainy season",
    "receives occasional remittances from a sibling working in the regional capital",
    "enrolled in a community-based microfinance cooperative",
    "shares a two-room dwelling with an extended family of seven",
    "food insecurity was noted; household reported skipping meals on several days last week",
    "regular attendance at the local community health worker outreach sessions",
    "has strong family support from spouse and adult children",
    "disclosed difficulty affording monthly medications",
    "primary language is local dialect; interpreter present during consultation",
]

IMPROVEMENT_PHRASES: list[str] = [
    "Patient reports improvement in symptoms since last visit.",
    "Condition appears stable on current regimen.",
    "Adherence to medication confirmed; tablet count done.",
    "Repeat vitals show improvement compared to previous review.",
    "No acute concerns today; plan to continue current management.",
]

DETERIORATION_PHRASES: list[str] = [
    "Condition has worsened since last review.",
    "Patient reports non-adherence to medication due to stock-out at local pharmacy.",
    "Emergency referral considered but patient and family declined transport.",
    "New complication identified requiring adjustment of treatment plan.",
    "Hospitalisation discussed with patient and family.",
]

FOLLOW_UP_PHRASES: list[str] = [
    "Review in four weeks or sooner if symptoms worsen.",
    "Follow-up blood work ordered; patient to return with results.",
    "Community health worker to conduct home visit within two weeks.",
    "Referred to district hospital outpatient clinic for specialist review.",
    "Patient counselled on danger signs and advised to report immediately.",
    "Monthly follow-up appointment scheduled.",
]

LOCAL_TERMS: dict[str, str] = {
    "clinic":    "dispensary",
    "ward":      "ipango (ward)",
    "medicine":  "dawa",
}

ETHNICITIES: list[str] = [
    "Rwandan",
    "Congolese",
    "Burundian",
    "Ugandan",
    "Tanzanian",
    "Other East African",
]

RELIGIONS: list[str] = [
    "Christian (Catholic)",
    "Christian (Protestant)",
    "Muslim",
    "Adventist",
    "Traditional / Animist",
    "None stated",
]

LSOA_CODES: list[str] = [
    "LK-001", "LK-002", "LK-003", "LK-004", "LK-005",
    "LK-006", "LK-007", "LK-008", "LK-009", "LK-010",
]

HOUSING_PROVIDERS: list[str] = [
    "Self-owned homestead",
    "Family compound",
    "Rented rural dwelling",
    "Refugee settlement housing",
    "NGO-supported shelter",
    None,
]

TEAMS: list[str] = [
    "Community Health Team",
    "Outpatient Team",
    "Inpatient Ward Team",
    "Social Work Team",
    "TB Programme Team",
]


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Patient:
    patient_id: str
    sex: str
    baseline_age: int
    conditions: list[str]
    facility: str
    start_date: datetime
    end_date: datetime
    deceased: bool = False
    deceased_note_index: Optional[int] = None
    ethnicity: Optional[str] = None
    religion: Optional[str] = None
    lsoa_code: Optional[str] = None
    housing_provider: Optional[str] = None
    considered_disabled: Optional[bool] = None
    lives_alone: Optional[bool] = None
    created_by_team: Optional[str] = None


@dataclass
class NoteRecord:
    note_id: int
    patient_id: str
    note_datetime: datetime
    note_category: str
    note_body: str
    recorded_by_role: str
    facility_label: str
    deceased_structured: Optional[bool]
    sex: str
    age_years_at_note: Optional[int]
    language_of_note: str
    ethnicity: Optional[str] = None
    religion: Optional[str] = None
    lsoa_code: Optional[str] = None
    housing_provider: Optional[str] = None
    considered_disabled: Optional[bool] = None
    lives_alone: Optional[bool] = None
    created_by_team: Optional[str] = None


# ---------------------------------------------------------------------------
# Patient generation
# ---------------------------------------------------------------------------

def generate_patient(index: int, rng: random.Random) -> Patient:
    """Create a single synthetic patient with demographics and conditions."""
    patient_id = f"P{index:05d}"
    sex = rng.choice(["male", "female", "female", "male", "other"])  # slight F skew
    baseline_age = rng.randint(18, 72)
    num_conditions = rng.randint(1, 3)
    conditions = rng.sample(CONDITIONS, k=num_conditions)

    facility = rng.choice(FACILITIES)

    # Each patient's observation window is a random sub-span within the global range
    total_days = (DATASET_END - DATASET_START).days
    span_years = rng.randint(*YEARS_SPAN_RANGE)
    span_days = span_years * 365
    latest_start = total_days - span_days
    offset_days = rng.randint(0, max(0, latest_start))
    start_date = DATASET_START + timedelta(days=offset_days)
    end_date = min(start_date + timedelta(days=span_days), DATASET_END)

    deceased = rng.random() < 0.20  # ~20 % of patients die during the window

    disability_conditions = {"epilepsy", "chronic kidney disease", "heart failure", "sickle cell disease"}
    considered_disabled = any(c in disability_conditions for c in conditions) or rng.random() < 0.15

    return Patient(
        patient_id=patient_id,
        sex=sex,
        baseline_age=baseline_age,
        conditions=conditions,
        facility=facility,
        start_date=start_date,
        end_date=end_date,
        deceased=deceased,
        ethnicity=rng.choice(ETHNICITIES),
        religion=rng.choice(RELIGIONS),
        lsoa_code=rng.choice(LSOA_CODES),
        housing_provider=rng.choice(HOUSING_PROVIDERS),
        considered_disabled=considered_disabled,
        lives_alone=rng.random() < 0.20,
        created_by_team=rng.choice(TEAMS),
    )


# ---------------------------------------------------------------------------
# Note body generation
# ---------------------------------------------------------------------------

def _vitals_sentence(rng: random.Random, condition: str) -> str:
    """Generate a plausible vitals string, influenced by primary condition."""
    if condition == "hypertension":
        systolic = rng.randint(130, 185)
        diastolic = rng.randint(85, 115)
    elif condition in ("heart failure", "chronic kidney disease"):
        systolic = rng.randint(100, 150)
        diastolic = rng.randint(65, 95)
    else:
        systolic = rng.randint(100, 135)
        diastolic = rng.randint(65, 88)

    hr = rng.randint(58, 108)
    temp_tenth = rng.randint(364, 389)
    temp = f"{temp_tenth // 10}.{temp_tenth % 10}"
    spo2 = rng.randint(93, 100) if condition != "asthma" else rng.randint(88, 98)

    return (
        f"Vitals: BP {systolic}/{diastolic} mmHg, HR {hr} bpm, "
        f"Temp {temp} °C, SpO₂ {spo2}%."
    )


def generate_note_body(
    patient: Patient,
    category: str,
    note_index: int,
    total_notes: int,
    note_date: datetime,
    rng: random.Random,
    is_near_death: bool = False,
) -> str:
    """
    Compose a realistic multi-sentence clinical note body.

    Longitudinal logic:
    - Early notes establish baseline and initial management.
    - Middle notes show evolution: stability, minor relapses, adherence issues.
    - Late notes may show deterioration or death approach.
    """
    primary_condition = patient.conditions[0]
    secondary_conditions = patient.conditions[1:]

    progress_fraction = note_index / max(total_notes - 1, 1)  # 0.0 → 1.0
    sentences: list[str] = []

    # --- Opening ---
    if category == "OPD":
        opener = rng.choice([
            f"Patient {patient.patient_id} presents to the outpatient dispensary for routine review.",
            "Patient attended the clinic today as scheduled.",
            "Patient self-referred today reporting new symptoms.",
        ])
    elif category == "Ward_round":
        opener = rng.choice([
            "Ward round review. Patient is currently admitted in the ipango (ward).",
            "Day review of admitted patient on the medical ward.",
            "Morning ward round. Patient remains hospitalised.",
        ])
    elif category == "Discharge_summary":
        opener = (
            "Discharge summary prepared following inpatient admission. "
            "Patient is being discharged today after clinical stabilisation."
        )
    elif category == "Community_visit":
        opener = (
            "Community health worker conducted a home visit to the patient's homestead "
            f"approximately {rng.randint(6, 20)} km from the nearest facility."
        )
    else:  # Social_work
        opener = (
            "Social work consultation conducted. Patient was seen at the health centre "
            "to discuss psychosocial support needs."
        )
    sentences.append(opener)

    # --- Complaints ---
    complaint_pool = COMPLAINTS_BY_CONDITION.get(primary_condition, ["general malaise"])
    n_complaints = rng.randint(1, 3)
    complaints = rng.sample(complaint_pool, k=min(n_complaints, len(complaint_pool)))
    if is_near_death:
        complaints = complaint_pool[:3]  # more severe symptom burden near death
    sentences.append(
        f"Presenting complaints: {', '.join(complaints)}."
    )

    # --- Vitals (not always in social work / community notes) ---
    if category not in ("Social_work",) and rng.random() > 0.25:
        sentences.append(_vitals_sentence(rng, primary_condition))

    # --- Clinical impression ---
    if progress_fraction < 0.3:
        impression = (
            f"Background history of {primary_condition} noted. "
            "Initial assessment and management plan discussed with patient and family."
        )
    elif progress_fraction < 0.65:
        phase = rng.choice(IMPROVEMENT_PHRASES if rng.random() > 0.35 else DETERIORATION_PHRASES)
        impression = (
            f"Known case of {primary_condition}"
            + (f" with background {secondary_conditions[0]}" if secondary_conditions else "")
            + f". {phase}"
        )
    else:
        phase = rng.choice(DETERIORATION_PHRASES if progress_fraction > 0.82 else IMPROVEMENT_PHRASES)
        impression = (
            f"Review of ongoing {primary_condition}"
            + (f" and {secondary_conditions[0]}" if secondary_conditions else "")
            + f". {phase}"
        )
    sentences.append(impression)

    # --- Near-death language ---
    if is_near_death:
        sentences.append(
            "Patient's condition has deteriorated significantly. "
            "Family members have been informed of the grave prognosis. "
            "Palliative and comfort measures are being prioritised."
        )

    # --- Medications ---
    meds = MEDICATIONS.get(primary_condition, ["paracetamol 1 g TDS"])
    if secondary_conditions:
        extra_meds = MEDICATIONS.get(secondary_conditions[0], [])
        meds = meds + extra_meds[:1]
    sentences.append(
        f"Current medications: {'; '.join(rng.sample(meds, k=min(2, len(meds))))}."
    )

    # --- Social context (not always included) ---
    if category in ("Community_visit", "Social_work") or rng.random() > 0.55:
        sentences.append(rng.choice(SOCIAL_CONTEXTS).capitalize() + ".")

    # --- Follow-up ---
    if not is_near_death:
        sentences.append(rng.choice(FOLLOW_UP_PHRASES))
    else:
        sentences.append(
            "No further outpatient follow-up planned at this stage; "
            "family to contact the health post if condition changes."
        )

    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Note generation
# ---------------------------------------------------------------------------

def _spread_dates(start: datetime, end: datetime, n: int, rng: random.Random) -> list[datetime]:
    """
    Generate n chronologically ordered datetimes between start and end.
    Gaps are random but ensure no two notes on the exact same second.
    """
    span_seconds = int((end - start).total_seconds())
    if span_seconds < n:
        span_seconds = n * 3600  # safety: force at least 1 h apart

    offsets = sorted(rng.sample(range(span_seconds), k=n))
    return [start + timedelta(seconds=o) for o in offsets]


def generate_notes_for_patient(
    patient: Patient,
    note_id_counter: list[int],  # mutable counter passed by reference
    rng: random.Random,
) -> list[NoteRecord]:
    """Generate all notes for a single patient."""
    num_notes = rng.randint(*NOTES_PER_PATIENT_RANGE)
    dates = _spread_dates(patient.start_date, patient.end_date, num_notes, rng)

    # If patient dies, flag the last 1–3 notes
    death_threshold_index = num_notes  # default: no death notes
    if patient.deceased:
        death_threshold_index = num_notes - rng.randint(1, min(3, num_notes))

    records: list[NoteRecord] = []
    for i, note_date in enumerate(dates):
        is_near_death = patient.deceased and i >= death_threshold_index
        is_final_note = i == num_notes - 1

        category = rng.choices(NOTE_CATEGORIES, weights=CATEGORY_WEIGHTS, k=1)[0]

        # Discharge summaries are rare; only emit near hospitalisations
        if category == "Discharge_summary" and rng.random() > 0.15:
            category = "Ward_round"

        age_at_note = patient.baseline_age + int((note_date - patient.start_date).days // 365)

        body = generate_note_body(
            patient=patient,
            category=category,
            note_index=i,
            total_notes=num_notes,
            note_date=note_date,
            rng=rng,
            is_near_death=is_near_death,
        )

        # deceased_structured: True only on the very last note for deceased patients
        if patient.deceased and is_final_note:
            deceased_flag: Optional[bool] = True
        elif is_near_death:
            deceased_flag = None  # uncertain / not yet confirmed
        else:
            deceased_flag = None

        role = rng.choice(ROLES)
        # Social work notes → social_worker; ward rounds → physician
        if category == "Social_work":
            role = "social_worker"
        elif category == "Ward_round":
            role = "physician"

        records.append(NoteRecord(
            note_id=note_id_counter[0],
            patient_id=patient.patient_id,
            note_datetime=note_date,
            note_category=category,
            note_body=body,
            recorded_by_role=role,
            facility_label=patient.facility,
            deceased_structured=deceased_flag,
            sex=patient.sex,
            age_years_at_note=age_at_note,
            language_of_note="en",
            ethnicity=patient.ethnicity,
            religion=patient.religion,
            lsoa_code=patient.lsoa_code,
            housing_provider=patient.housing_provider,
            considered_disabled=patient.considered_disabled,
            lives_alone=patient.lives_alone,
            created_by_team=patient.created_by_team,
        ))
        note_id_counter[0] += 1

    return records


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: list[str] = [
    "LAS ID",
    "CASENOTE DATE",
    "CASENOTE TYPE",
    "CASENOTE DETAILS",
]

VALID_CATEGORIES: set[str] = set(NOTE_CATEGORIES)
VALID_SEXES: set[str] = {"male", "female", "other", "unknown"}
VALID_ROLES: set[str] = set(ROLES)


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Run basic schema and integrity checks on the generated DataFrame.
    Raises AssertionError with a descriptive message on first failure.
    """
    # Required columns present
    for col in REQUIRED_COLUMNS:
        assert col in df.columns, f"Missing required column: {col}"

    # LAS ID is positive integer
    assert (df["LAS ID"] > 0).all(), "LAS ID must be a positive integer"

    # No nulls in required fields
    for col in REQUIRED_COLUMNS:
        assert df[col].notna().all(), f"Null values found in required column: {col}"

    # CASENOTE DETAILS is non-empty
    assert (df["CASENOTE DETAILS"].str.strip().str.len() > 0).all(), \
        "Empty CASENOTE DETAILS found"

    # CASENOTE TYPE values
    invalid_cats = set(df["CASENOTE TYPE"].unique()) - VALID_CATEGORIES
    assert not invalid_cats, f"Invalid CASENOTE TYPE values: {invalid_cats}"

    # CASENOTE DATE is parseable and ordered per patient
    df["CASENOTE DATE"] = pd.to_datetime(df["CASENOTE DATE"])
    for las_id, grp in df.groupby("LAS ID"):
        assert grp["CASENOTE DATE"].is_monotonic_increasing, \
            f"CASENOTE DATE not monotonically increasing for LAS ID {las_id}"

    # Optional column checks
    if "GENDER" in df.columns:
        invalid_sex = set(df["GENDER"].dropna().unique()) - VALID_SEXES
        assert not invalid_sex, f"Invalid GENDER values: {invalid_sex}"

    if "DECEASED FLAG" in df.columns:
        valid_deceased = {True, False, None}
        actual = set(df["DECEASED FLAG"].unique())
        invalid_deceased = actual - valid_deceased
        assert not invalid_deceased, \
            f"DECEASED FLAG contains unexpected values: {invalid_deceased}"

    print(
        f"  [validation] PASSED — {len(df):,} rows, "
        f"{df['LAS ID'].nunique()} patients, "
        f"LAS IDs: {sorted(df['LAS ID'].unique().tolist())}"
    )


# ---------------------------------------------------------------------------
# README writer
# ---------------------------------------------------------------------------

def write_readme(
    output_path: Path,
    df: pd.DataFrame,
    num_patients: int,
    seed: int,
) -> None:
    """Write a plain-text README summarising the synthetic dataset."""
    date_min = pd.to_datetime(df["CASENOTE DATE"]).min().strftime("%Y-%m-%d")
    date_max = pd.to_datetime(df["CASENOTE DATE"]).max().strftime("%Y-%m-%d")
    category_counts = df["CASENOTE TYPE"].value_counts().to_dict()
    cat_lines = "\n".join(
        f"    {k:<25} {v:>5}" for k, v in sorted(category_counts.items())
    )

    content = textwrap.dedent(f"""\
    ================================================================================
    SYNTHETIC LONGITUDINAL CLINICAL NOTES — STUDENT DATASET
    ================================================================================

    DATA ORIGIN
    -----------
    This dataset is FULLY SYNTHETIC. It was programmatically generated using
    randomly constructed patient profiles and templated clinical note bodies.
    No real patient data, hospital records, or identifiable health information
    was used or referenced in any way.

    SETTING
    -------
    {SETTING_LABEL}

    All facility names, patient identifiers, and clinical details are fictional.

    DATASET SUMMARY
    ---------------
    Number of patients        : {num_patients}
    Total note rows           : {len(df):,}
    Date range                : {date_min} to {date_max}
    Random seed               : {seed}

    NOTE CATEGORY DISTRIBUTION
    --------------------------
{cat_lines}

    SCHEMA
    ------
    LAS ID                — Positive integer patient identifier
    CASENOTE DATE         — ISO 8601 datetime (UTC-naive)
    CASENOTE TYPE         — One of: {', '.join(NOTE_CATEGORIES)}
    CASENOTE DETAILS      — Free-text clinical note content
    GENDER                — male | female | other | unknown
    DECEASED FLAG         — True if note records patient death; null otherwise
    ETHNICITY             — Patient ethnic background
    RELIGION              — Patient religion
    LSOA CODE             — Area code (fictional Lake Kivu district codes)
    HOUSING PROVIDER      — Housing arrangement; null if not recorded
    CONSIDERED DISABLED   — True if patient has a disability; null otherwise
    LIVES ALONE FLAG      — True if patient lives alone; null otherwise
    CREATED BY TEAM       — Clinical team responsible for the note

    INTENDED USE
    ------------
    This dataset is intended solely for research, development, and educational
    purposes — specifically for testing and demonstrating NLP pipelines for
    longitudinal clinical summarisation in resource-limited settings.

    LICENSE / RESTRICTIONS
    ----------------------
    This dataset is synthetic and carries no patient privacy obligations.
    It must not be presented as real clinical data.

    ================================================================================
    """)

    output_path.write_text(content, encoding="utf-8")
    print(f"  [readme] Written → {output_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_dataframe(records: list[NoteRecord]) -> pd.DataFrame:
    """Convert NoteRecord instances to a sorted DataFrame using API-expected column names."""
    rows = [
        {
            "LAS ID":               int(r.patient_id.lstrip("P").lstrip("0") or "0"),
            "CASENOTE DATE":        r.note_datetime.strftime("%Y-%m-%dT%H:%M:%S"),
            "CASENOTE TYPE":        r.note_category,
            "CASENOTE DETAILS":     r.note_body,
            "GENDER":               r.sex,
            "DECEASED FLAG":        r.deceased_structured,
            "ETHNICITY":            r.ethnicity,
            "RELIGION":             r.religion,
            "LSOA CODE":            r.lsoa_code,
            "HOUSING PROVIDER":     r.housing_provider,
            "CONSIDERED DISABLED":  r.considered_disabled,
            "LIVES ALONE FLAG":     r.lives_alone,
            "CREATED BY TEAM":      r.created_by_team,
        }
        for r in records
    ]
    df = pd.DataFrame(rows)
    df = df.sort_values(["LAS ID", "CASENOTE DATE"]).reset_index(drop=True)
    return df


def main(num_patients: int = NUM_PATIENTS, seed: int = RANDOM_SEED) -> None:
    """Entry point: generate patients → notes → validate → write outputs."""
    print(f"\n{'='*64}")
    print(f"  Synthetic Notes Generator — {SETTING_LABEL}")
    print(f"  Patients: {num_patients}  |  Seed: {seed}")
    print(f"{'='*64}\n")

    rng = random.Random(seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate patients
    patients: list[Patient] = [
        generate_patient(i + 1, rng) for i in range(num_patients)
    ]
    print(f"  [patients] Generated {len(patients)} patients")
    for p in patients:
        print(
            f"    {p.patient_id}  sex={p.sex:<7}  age={p.baseline_age:<3}  "
            f"conditions={p.conditions}  deceased={p.deceased}"
        )

    # 2. Generate notes
    note_id_counter = [1]  # mutable so generate_notes_for_patient can increment it
    all_records: list[NoteRecord] = []
    for patient in patients:
        notes = generate_notes_for_patient(patient, note_id_counter, rng)
        all_records.extend(notes)
        print(f"    {patient.patient_id}: {len(notes)} notes generated")

    print(f"\n  [notes] Total records: {len(all_records):,}")

    # 3. Build DataFrame
    df = build_dataframe(all_records)

    # 4. Validate
    print("\n  [validation] Running schema checks…")
    validate_dataset(df.copy())

    # 5. Write CSV
    csv_path = OUTPUT_DIR / "synthetic_notes.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"  [csv] Written → {csv_path}  ({len(df):,} rows)")

    # 6. Write README
    readme_path = OUTPUT_DIR / "README_student.txt"
    write_readme(readme_path, df, num_patients, seed)

    print(f"\n{'='*64}")
    print("  Done. Output files:")
    print(f"    {csv_path}")
    print(f"    {readme_path}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
