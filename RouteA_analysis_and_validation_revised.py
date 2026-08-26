#!/usr/bin/env python3
"""Source-aware rule-based respiratory phenotyping and clinician validation.

This script is designed for the Route A manuscript targeting BMC Medical
Informatics and Decision Making. It supports two workflows:

1. develop: build de-identified phenotype flags, aggregate audit tables, and
   stratified blinded validation samples from the source workbook.
2. validate: import the completed adjudication workbook, calculate balanced-sample
   primary metrics, inverse-probability-weighted sensitivity estimates, inter-rater
   agreement, and final tables and figures without exporting direct identifiers
   or source text.

The source workbook contains Chinese field names and Chinese clinical text.
All code comments and exported publication labels are in English. Direct
identifiers are never written to publication outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOFTWARE_VERSION = "1.2.0"

# -----------------------------------------------------------------------------
# Source schema and concept sets
# -----------------------------------------------------------------------------
STRUCTURED_FIELDS = ["诊断(有索引)", "初步诊断", "门(急)诊诊断"]
CURRENT_NOTE_FIELDS = ["现病史", "主诉"]
HISTORY_FIELDS = ["既往史"]
SMOKING_FIELDS = ["个人史", "既往史", "现病史", "主诉", "诊断(有索引)", "初步诊断", "门(急)诊诊断"]
ALL_PHENOTYPE_FIELDS = STRUCTURED_FIELDS + CURRENT_NOTE_FIELDS + HISTORY_FIELDS

ASTHMA_TERMS = [
    "支气管哮喘", "咳嗽变异性哮喘", "变应性哮喘", "过敏性哮喘", "哮喘",
    "bronchial asthma", "cough-variant asthma", "cough variant asthma",
    "allergic asthma", "asthma",
]
COPD_TERMS = [
    "慢性阻塞性肺疾病", "慢性阻塞性肺病", "慢阻肺", "慢性阻塞性肺气肿",
    "copd", "chronic obstructive pulmonary disease",
]
NEGATION_TERMS = [
    "否认", "未见", "未发现", "未诊断", "没有", "排除", "除外", "不考虑",
    "不是", "未患", "阴性", "未提示", "不支持", "可能性小", "无明确", "无明显",
]
UNCERTAINTY_TERMS = [
    "疑似", "待排", "待除外", "待排除", "考虑", "可能", "不除外", "倾向",
    "可疑", "待查", "拟诊", "尚不能排除",
]
EXACERBATION_EXCLUSIONS = [
    "非急性发作", "非急性期", "缓解期", "稳定期", "无急性发作", "否认急性发作",
    "排除急性发作", "既往急性发作", "曾急性发作",
]
ASTHMA_RE = re.compile("|".join(re.escape(x) for x in ASTHMA_TERMS), re.I)
COPD_RE = re.compile("|".join(re.escape(x) for x in COPD_TERMS), re.I)
EXACERBATION_RE = re.compile(
    r"(?:(?:支气管)?哮喘.{0,10}(?:急性发作|急性加重|急性期)|"
    r"(?:急性发作|急性加重).{0,10}(?:支气管)?哮喘|"
    r"acute exacerbation of asthma|asthma exacerbation)", re.I
)
EXPLICIT_COEXISTENCE_RE = re.compile(
    r"(?:哮喘.{0,8}(?:慢阻肺|慢性阻塞性肺病|慢性阻塞性肺疾病).{0,8}(?:重叠|共存)|"
    r"(?:慢阻肺|慢性阻塞性肺病|慢性阻塞性肺疾病).{0,8}哮喘.{0,8}(?:重叠|共存)|"
    r"哮喘[-—–/]?copd重叠|asthma[- ]copd overlap|\bacos?\b)", re.I
)
SEGMENT_RE = re.compile(r"[\n\r\t;；。.!?？,，、]+")


@dataclass(frozen=True)
class PhenotypeSpec:
    name: str
    pattern: re.Pattern[str]
    exacerbation_specific: bool = False


PHENOTYPES = {
    "asthma": PhenotypeSpec("asthma", ASTHMA_RE),
    "copd": PhenotypeSpec("copd", COPD_RE),
    "acute_exacerbation": PhenotypeSpec("acute_exacerbation", EXACERBATION_RE, True),
}


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------
def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def parse_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string").str.extract(r"([-+]?\d+(?:\.\d+)?)", expand=False),
        errors="coerce",
    )


def parse_age(series: pd.Series) -> pd.Series:
    text = series.astype("string").fillna("")
    value = pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    month = text.str.contains("月", na=False) & ~text.str.contains("岁", na=False)
    day = text.str.contains("天", na=False) & ~text.str.contains("月|岁", na=False)
    value.loc[month] = value.loc[month] / 12.0
    value.loc[day] = value.loc[day] / 365.25
    return value


def stable_hash(value: object, salt: str, prefix: str) -> str:
    raw = "" if pd.isna(value) else str(value).strip()
    return prefix + hashlib.sha256((salt + raw).encode("utf-8")).hexdigest()[:14]


def first_diagnosis_item(value: object) -> str:
    text = normalize_text(value)
    return re.split(r"[,，;；。]", text)[0].strip() if text else ""


def redact_excerpt(value: object, max_length: int = 650) -> str:
    text = normalize_text(value)
    text = re.sub(r"(?<!\d)\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}日?", "[DATE]", text)
    text = re.sub(r"(?<!\d)1\d{10}(?!\d)", "[PHONE]", text)
    text = re.sub(r"(?<!\d)\d{6,}(?!\d)", "[ID]", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    return text[:max_length]


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return max(0.0, center - half), min(1.0, center + half)


# -----------------------------------------------------------------------------
# Source-aware rule engine
# -----------------------------------------------------------------------------
def classify_segmented_text(value: object, spec: PhenotypeSpec) -> str:
    """Return definite, uncertain, negated, or absent for one source field."""
    text = normalize_text(value)
    if not text or not spec.pattern.search(text):
        return "absent"
    found_uncertain = False
    found_negated = False
    for segment in SEGMENT_RE.split(text):
        if not segment:
            continue
        for match in spec.pattern.finditer(segment):
            before = segment[max(0, match.start() - 24):match.start()]
            after = segment[match.end():match.end() + 16]
            negated = any(term in before for term in NEGATION_TERMS) or any(
                term in after for term in ["排除", "除外", "不考虑", "不支持"]
            )
            if spec.exacerbation_specific and any(term in segment for term in EXACERBATION_EXCLUSIONS):
                negated = True
            if negated:
                found_negated = True
                continue
            if any(term in before or term in after for term in UNCERTAINTY_TERMS):
                found_uncertain = True
                continue
            return "definite"
    if found_uncertain:
        return "uncertain"
    if found_negated:
        return "negated"
    return "absent"


def classify_series(series: pd.Series, spec: PhenotypeSpec) -> pd.Series:
    normalized = series.astype("string").fillna("").str.normalize("NFKC").str.lower()
    screen_pattern = {
        "asthma": "哮喘|asthma",
        "copd": "慢阻肺|慢性阻塞性肺|copd|chronic obstructive pulmonary disease",
        "acute_exacerbation": "哮喘|asthma",
    }[spec.name]
    candidate = normalized.str.contains(screen_pattern, regex=True, case=False, na=False)
    output = pd.Series("absent", index=series.index, dtype="object")
    candidate_index = candidate[candidate].index
    if len(candidate_index):
        output.loc[candidate_index] = [
            classify_segmented_text(value, spec) for value in series.loc[candidate_index].tolist()
        ]
    return output


def extract_smoking_status(row: pd.Series) -> tuple[str, str]:
    """Extract current, former, never, or unknown using field-local clauses."""
    current = former = never = explicit_current = False
    evidence: list[str] = []
    for field in SMOKING_FIELDS:
        text = normalize_text(row.get(field, ""))
        if not text:
            continue
        for segment in SEGMENT_RE.split(text):
            if not segment or not any(term in segment for term in ["吸烟", "烟草", "戒烟", "smok"]):
                continue
            if any(term in segment for term in [
                "否认吸烟", "无吸烟史", "从不吸烟", "不吸烟", "未吸烟", "无烟酒嗜好", "无吸烟嗜好"
            ]):
                never = True
                evidence.append(f"{field}: never: {segment[:180]}")
            if any(term in segment for term in [
                "戒烟", "已戒", "曾吸烟", "曾经吸烟", "既往吸烟", "既往有吸烟史"
            ]) and "未戒烟" not in segment:
                former = True
                evidence.append(f"{field}: former: {segment[:180]}")
            quantity = bool(re.search(
                r"(?:吸烟史[:：]?\s*)?\d+(?:\.\d+)?\s*(?:年|支[/／]?(?:日|天)|包[/／]?(?:日|天))",
                segment,
            ))
            negative_smoking = any(term in segment for term in [
                "否认吸烟", "无吸烟史", "从不吸烟", "不吸烟", "未吸烟"
            ])
            if any(term in segment for term in ["目前吸烟", "现吸烟", "仍吸烟", "未戒烟"]) or (
                ("吸烟" in segment or "smok" in segment) and quantity and not negative_smoking
            ):
                current = True
                evidence.append(f"{field}: current: {segment[:180]}")
            if any(term in segment for term in ["目前吸烟", "现吸烟", "仍吸烟", "未戒烟"]):
                explicit_current = True
    if current and former:
        status = "current" if explicit_current else "former"
    elif current:
        status = "current"
    elif former:
        status = "former"
    elif never:
        status = "never"
    else:
        status = "unknown"
    return status, " | ".join(evidence[:4])


def build_development_dataset(input_xlsx: Path, salt: str) -> pd.DataFrame:
    required = ["住院号pi", "住院流水号pv", "年龄", "性别", "身高", "体重"] + ALL_PHENOTYPE_FIELDS + ["个人史"]
    # Restrict import to the required fields. This substantially reduces memory
    # and parsing time for wide workbooks containing large report-text columns.
    try:
        df = pd.read_excel(
            input_xlsx, sheet_name="Data", usecols=required, dtype=object, engine="openpyxl"
        )
    except ValueError as exc:
        raise ValueError(f"The source workbook does not contain the required schema: {exc}") from exc
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required source columns are missing: {missing}")

    df["patient_id"] = df["住院号pi"].map(lambda value: stable_hash(value, salt, "P"))
    df["admission_id"] = df["住院流水号pv"].map(lambda value: stable_hash(value, salt, "A"))
    df["age_years"] = parse_age(df["年龄"])
    df["adult"] = df["age_years"] >= 18
    sex = df["性别"].astype("string").fillna("")
    df["sex"] = np.select(
        [sex.str.contains("男|male|^m$", case=False, regex=True), sex.str.contains("女|female|^f$", case=False, regex=True)],
        ["Male", "Female"],
        default="Unknown",
    )
    height = parse_number(df["身高"])
    height = height.where(~height.between(1.2, 2.2), height * 100)
    weight = parse_number(df["体重"])
    df["height_cm"] = height.where(height.between(120, 220))
    df["weight_kg"] = weight.where(weight.between(25, 200))
    df["bmi"] = df["weight_kg"] / ((df["height_cm"] / 100) ** 2)
    df["bmi"] = df["bmi"].where(df["bmi"].between(10, 60))

    for phenotype, spec in PHENOTYPES.items():
        statuses = []
        for field in ALL_PHENOTYPE_FIELDS:
            column = f"{phenotype}__{field}"
            df[column] = classify_series(df[field], spec)
            statuses.append(column)
        structured_columns = [f"{phenotype}__{field}" for field in STRUCTURED_FIELDS]
        current_columns = [f"{phenotype}__{field}" for field in CURRENT_NOTE_FIELDS]
        history_columns = [f"{phenotype}__{field}" for field in HISTORY_FIELDS]
        df[f"{phenotype}_structured"] = df[structured_columns].eq("definite").any(axis=1)
        df[f"{phenotype}_current_text"] = df[current_columns].eq("definite").any(axis=1)
        df[f"{phenotype}_history"] = df[history_columns].eq("definite").any(axis=1)
        df[f"{phenotype}_hybrid_current"] = df[f"{phenotype}_structured"] | df[f"{phenotype}_current_text"]
        df[f"{phenotype}_history_inclusive"] = df[f"{phenotype}_hybrid_current"] | df[f"{phenotype}_history"]
        df[f"{phenotype}_uncertain_any"] = df[statuses].eq("uncertain").any(axis=1)
        df[f"{phenotype}_negated_any"] = df[statuses].eq("negated").any(axis=1)

    first_indexed = df["诊断(有索引)"].map(first_diagnosis_item)
    first_initial = df["初步诊断"].map(first_diagnosis_item)
    for phenotype, pattern in [("asthma", ASTHMA_RE), ("copd", COPD_RE)]:
        df[f"{phenotype}_first_indexed"] = first_indexed.map(lambda text: bool(pattern.search(text)))
        df[f"{phenotype}_first_initial"] = first_initial.map(lambda text: bool(pattern.search(text)))
        structured_columns = [f"{phenotype}__{field}" for field in STRUCTURED_FIELDS]
        df[f"{phenotype}_structured_source_count"] = df[structured_columns].eq("definite").sum(axis=1)
        df[f"{phenotype}_high_specificity"] = (
            df[f"{phenotype}_first_indexed"]
            | df[f"{phenotype}_first_initial"]
            | (df[f"{phenotype}_structured_source_count"] >= 2)
        )

    combined = df[ALL_PHENOTYPE_FIELDS].fillna("").astype(str).agg("。".join, axis=1)
    df["explicit_asthma_copd_coexistence_term"] = combined.map(
        lambda text: bool(EXPLICIT_COEXISTENCE_RE.search(normalize_text(text)))
    )

    candidate = pd.Series(False, index=df.index)
    for field in SMOKING_FIELDS:
        candidate |= df[field].astype("string").fillna("").str.contains(
            "吸烟|烟草|戒烟|smok", case=False, regex=True, na=False
        )
    smoking_status = np.full(len(df), "unknown", dtype=object)
    smoking_evidence = np.full(len(df), "", dtype=object)
    for position in np.flatnonzero(candidate.to_numpy()):
        status, evidence = extract_smoking_status(df.iloc[position])
        smoking_status[position] = status
        smoking_evidence[position] = evidence
    df["smoking_status"] = smoking_status
    df["smoking_evidence"] = smoking_evidence
    df["ever_smoking"] = df["smoking_status"].isin(["current", "former"])
    return df


# -----------------------------------------------------------------------------
# Validation sampling
# -----------------------------------------------------------------------------
def stratified_binary_sample(
    df: pd.DataFrame,
    phenotype_name: str,
    algorithm_column: str,
    rng: np.random.Generator,
    positive_n: int = 100,
    negative_n: int = 100,
) -> pd.DataFrame:
    selected: list[pd.DataFrame] = []
    for label, target_n in [("positive", positive_n), ("negative", negative_n)]:
        mask = df[algorithm_column].astype(bool) if label == "positive" else ~df[algorithm_column].astype(bool)
        pool = df.loc[mask].sample(frac=1, random_state=int(rng.integers(1, 2**31 - 1)))
        # The validation frame uses one randomly selected record per patient in
        # each algorithm stratum. Sampling probabilities therefore refer to
        # this unique-patient record frame, not to all repeated source records.
        pool = pool.drop_duplicates("patient_id", keep="first")
        population_n = len(pool)
        n = min(target_n, population_n)
        picked = pool.sample(n=n, random_state=int(rng.integers(1, 2**31 - 1))).copy()
        picked["algorithm_label"] = label
        picked["sampling_stratum"] = label
        picked["sampling_probability"] = n / max(population_n, 1)
        selected.append(picked)
    sample = pd.concat(selected, ignore_index=True).sample(
        frac=1, random_state=int(rng.integers(1, 2**31 - 1))
    ).reset_index(drop=True)
    sample["sample_id"] = [f"{phenotype_name.upper()}-{i + 1:03d}" for i in range(len(sample))]
    sample["target_phenotype"] = phenotype_name
    return sample


def stratified_multiclass_sample(
    df: pd.DataFrame,
    algorithm_column: str,
    phenotype_name: str,
    classes: Sequence[str],
    per_class_n: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    selected: list[pd.DataFrame] = []
    for label in classes:
        pool = df.loc[df[algorithm_column].astype(str) == label].sample(
            frac=1, random_state=int(rng.integers(1, 2**31 - 1))
        )
        pool = pool.drop_duplicates("patient_id", keep="first")
        population_n = len(pool)
        n = min(per_class_n, population_n)
        picked = pool.sample(n=n, random_state=int(rng.integers(1, 2**31 - 1))).copy()
        picked["algorithm_label"] = label
        picked["sampling_stratum"] = label
        picked["sampling_probability"] = n / max(population_n, 1)
        selected.append(picked)
    sample = pd.concat(selected, ignore_index=True).sample(
        frac=1, random_state=int(rng.integers(1, 2**31 - 1))
    ).reset_index(drop=True)
    sample["sample_id"] = [f"{phenotype_name.upper()}-{i + 1:03d}" for i in range(len(sample))]
    sample["target_phenotype"] = phenotype_name
    return sample


def exhaustive_positive_binary_sample(
    df: pd.DataFrame,
    phenotype_name: str,
    algorithm_column: str,
    rng: np.random.Generator,
    negative_n: int = 100,
) -> pd.DataFrame:
    positive = df.loc[df[algorithm_column].astype(bool)].copy()
    positive["algorithm_label"] = "positive"
    positive["sampling_stratum"] = "positive"
    positive["sampling_probability"] = 1.0
    negative_pool = df.loc[~df[algorithm_column].astype(bool)].sample(
        frac=1, random_state=int(rng.integers(1, 2**31 - 1))
    )
    negative_pool = negative_pool.drop_duplicates("patient_id", keep="first")
    population_n = len(negative_pool)
    n = min(negative_n, population_n)
    negative = negative_pool.sample(n=n, random_state=int(rng.integers(1, 2**31 - 1))).copy()
    negative["algorithm_label"] = "negative"
    negative["sampling_stratum"] = "negative"
    negative["sampling_probability"] = n / max(population_n, 1)
    sample = pd.concat([positive, negative], ignore_index=True).sample(
        frac=1, random_state=int(rng.integers(1, 2**31 - 1))
    ).reset_index(drop=True)
    sample["sample_id"] = [f"{phenotype_name.upper()}-{i + 1:03d}" for i in range(len(sample))]
    sample["target_phenotype"] = phenotype_name
    return sample


def export_blinded_validation_csv(sample: pd.DataFrame, output_csv: Path) -> None:
    text_fields = STRUCTURED_FIELDS + CURRENT_NOTE_FIELDS + HISTORY_FIELDS + ["个人史"]
    output = sample[["sample_id", "target_phenotype", "patient_id", "admission_id", "age_years", "sex"]].copy()
    for field in text_fields:
        output[f"{field}_excerpt"] = sample[field].map(redact_excerpt)
    output["Reviewer label"] = ""
    output["Reviewer confidence (High/Moderate/Low)"] = ""
    output["Evidence source field"] = ""
    output["Evidence phrase"] = ""
    output["Reason for uncertain or negative"] = ""
    output["Reviewer comments"] = ""
    output.to_csv(output_csv, index=False, encoding="utf-8-sig")


# -----------------------------------------------------------------------------
# Validation metrics
# -----------------------------------------------------------------------------
def weighted_confusion_binary(reference: np.ndarray, predicted: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    tp = float(weight[(reference == 1) & (predicted == 1)].sum())
    tn = float(weight[(reference == 0) & (predicted == 0)].sum())
    fp = float(weight[(reference == 0) & (predicted == 1)].sum())
    fn = float(weight[(reference == 1) & (predicted == 0)].sum())
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else math.nan


def binary_metrics(reference: np.ndarray, predicted: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    c = weighted_confusion_binary(reference, predicted, weight)
    sensitivity = safe_ratio(c["TP"], c["TP"] + c["FN"])
    specificity = safe_ratio(c["TN"], c["TN"] + c["FP"])
    ppv = safe_ratio(c["TP"], c["TP"] + c["FP"])
    npv = safe_ratio(c["TN"], c["TN"] + c["FN"])
    accuracy = safe_ratio(c["TP"] + c["TN"], sum(c.values()))
    f1 = safe_ratio(2 * ppv * sensitivity, ppv + sensitivity) if not (math.isnan(ppv) or math.isnan(sensitivity)) else math.nan
    return {**c, "sensitivity": sensitivity, "specificity": specificity, "PPV": ppv, "NPV": npv, "accuracy": accuracy, "F1": f1}


def cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str], weights: Sequence[float] | None = None) -> float:
    a = np.asarray(labels_a, dtype=object)
    b = np.asarray(labels_b, dtype=object)
    valid = (a != "") & (b != "")
    a, b = a[valid], b[valid]
    if len(a) == 0:
        return math.nan
    w = np.ones(len(a), dtype=float) if weights is None else np.asarray(weights, dtype=float)[valid]
    categories = sorted(set(a.tolist()) | set(b.tolist()))
    total = w.sum()
    observed = w[a == b].sum() / total
    pa = {category: w[a == category].sum() / total for category in categories}
    pb = {category: w[b == category].sum() / total for category in categories}
    expected = sum(pa[category] * pb[category] for category in categories)
    return (observed - expected) / (1 - expected) if expected < 1 else math.nan


def iter_patient_cluster_bootstrap(data: pd.DataFrame, n_bootstrap: int, seed: int):
    """Yield patient-cluster bootstrap samples while preserving multiplicity."""
    if data.empty or n_bootstrap <= 0:
        return
    work = data.copy()
    if "patient_id" not in work.columns:
        work["patient_id"] = np.arange(len(work)).astype(str)
    clusters = [group.index.to_numpy() for _, group in work.groupby("patient_id", sort=False)]
    if not clusters:
        return
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        selected = rng.integers(0, len(clusters), size=len(clusters))
        indices = np.concatenate([clusters[i] for i in selected])
        yield work.loc[indices].copy()


def agreement_summary(data: pd.DataFrame, n_bootstrap: int, seed: int) -> dict[str, float]:
    """Raw agreement and Cohen kappa with patient-cluster bootstrap intervals."""
    valid = data.loc[
        (data["Reviewer A label"].astype(str) != "")
        & (data["Reviewer B label"].astype(str) != "")
    ].copy()
    if valid.empty:
        return {
            "double_reviewed_n": 0,
            "raw_agreement": math.nan,
            "raw_agreement_ci_low": math.nan,
            "raw_agreement_ci_high": math.nan,
            "cohen_kappa": math.nan,
            "cohen_kappa_ci_low": math.nan,
            "cohen_kappa_ci_high": math.nan,
        }
    raw = float((valid["Reviewer A label"] == valid["Reviewer B label"]).mean())
    kappa = cohen_kappa(valid["Reviewer A label"].astype(str), valid["Reviewer B label"].astype(str))
    raw_boot: list[float] = []
    kappa_boot: list[float] = []
    for boot in iter_patient_cluster_bootstrap(valid, n_bootstrap, seed):
        raw_boot.append(float((boot["Reviewer A label"] == boot["Reviewer B label"]).mean()))
        kappa_boot.append(cohen_kappa(boot["Reviewer A label"].astype(str), boot["Reviewer B label"].astype(str)))
    def interval(values: list[float]) -> tuple[float, float]:
        arr = np.asarray(values, dtype=float)
        return (float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))) if len(arr) else (math.nan, math.nan)
    raw_low, raw_high = interval(raw_boot)
    kap_low, kap_high = interval(kappa_boot)
    return {
        "double_reviewed_n": int(len(valid)),
        "raw_agreement": raw,
        "raw_agreement_ci_low": raw_low,
        "raw_agreement_ci_high": raw_high,
        "cohen_kappa": kappa,
        "cohen_kappa_ci_low": kap_low,
        "cohen_kappa_ci_high": kap_high,
    }


def bootstrap_binary_metrics(data: pd.DataFrame, n_bootstrap: int, seed: int) -> dict[str, tuple[float, float]]:
    """Patient-cluster bootstrap for inverse-probability-weighted metrics.

    Records from the same patient are resampled together, including the uncommon
    case in which a patient appears in more than one algorithm stratum. This
    preserves within-patient dependence more faithfully than independently
    resampling overlapping clusters within strata.
    """
    rng = np.random.default_rng(seed)
    metric_names = ["sensitivity", "specificity", "PPV", "NPV", "accuracy", "F1"]
    if data.empty or n_bootstrap <= 0:
        return {name: (math.nan, math.nan) for name in metric_names}

    work = data.copy()
    work["_tp"] = work["analysis_weight"] * ((work["reference_binary"] == 1) & (work["predicted_binary"] == 1))
    work["_tn"] = work["analysis_weight"] * ((work["reference_binary"] == 0) & (work["predicted_binary"] == 0))
    work["_fp"] = work["analysis_weight"] * ((work["reference_binary"] == 0) & (work["predicted_binary"] == 1))
    work["_fn"] = work["analysis_weight"] * ((work["reference_binary"] == 1) & (work["predicted_binary"] == 0))
    if "patient_id" not in work.columns:
        work["patient_id"] = np.arange(len(work)).astype(str)

    clusters = work.groupby("patient_id", sort=False)[["_tp", "_tn", "_fp", "_fn"]].sum().to_numpy(float)
    n_clusters = len(clusters)
    if n_clusters == 0:
        return {name: (math.nan, math.nan) for name in metric_names}
    draws = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    totals = clusters[draws].sum(axis=1)
    tp, tn, fp, fn = totals.T

    def divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)

    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    ppv = divide(tp, tp + fp)
    npv = divide(tn, tn + fn)
    accuracy = divide(tp + tn, tp + tn + fp + fn)
    f1 = divide(2 * ppv * sensitivity, ppv + sensitivity)
    values = {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "PPV": ppv,
        "NPV": npv,
        "accuracy": accuracy,
        "F1": f1,
    }
    return {
        name: (
            float(np.nanpercentile(values[name], 2.5)),
            float(np.nanpercentile(values[name], 97.5)),
        )
        for name in metric_names
    }


def prepare_patient_balanced_frame(sheet: pd.DataFrame) -> pd.DataFrame:
    """Retain one randomly ordered record per patient within algorithm stratum.

    The locked samples were randomized before sample identifiers were assigned.
    Collapsing by stratum and patient therefore reproduces the prespecified
    patient-balanced performance frame while retaining all reviewed records for
    qualitative error analysis.
    """
    required = ["sampling_stratum", "patient_id"]
    if any(column not in sheet.columns for column in required):
        return sheet.copy()
    return sheet.drop_duplicates(["sampling_stratum", "patient_id"], keep="first").copy()

def _binary_analysis_rows(
    data: pd.DataFrame,
    phenotype: str,
    analysis_label: str,
    n_bootstrap: int,
    seed: int,
) -> list[dict[str, object]]:
    if data.empty:
        return []
    result = binary_metrics(
        data.reference_binary.to_numpy(int),
        data.predicted_binary.to_numpy(int),
        data.analysis_weight.to_numpy(float),
    )
    intervals = bootstrap_binary_metrics(data, n_bootstrap=n_bootstrap, seed=seed)
    rows: list[dict[str, object]] = []
    for metric in ["PPV", "NPV", "sensitivity", "specificity", "F1", "accuracy"]:
        low, high = intervals[metric]
        rows.append({
            "phenotype": phenotype,
            "analysis": analysis_label,
            "metric": metric,
            "estimate": result[metric],
            "ci_low": low,
            "ci_high": high,
            "reviewed_n": len(data),
        })
    return rows


def validate_sheet_completeness(sheet: pd.DataFrame, phenotype: str) -> None:
    """Fail closed when a clinical review workbook is incomplete or malformed."""
    binary_labels = {"Definite present", "Definite absent", "Uncertain", "Insufficient documentation"}
    smoking_labels = {"Current", "Former", "Never", "Unknown", "Insufficient documentation"}
    allowed_reference = smoking_labels if phenotype == "smoking_status" else binary_labels
    allowed_algorithm = {"current", "former", "never", "unknown"} if phenotype == "smoking_status" else {"positive", "negative"}

    if sheet["sample_id"].astype(str).duplicated().any():
        duplicates = sheet.loc[sheet["sample_id"].astype(str).duplicated(), "sample_id"].astype(str).tolist()[:5]
        raise ValueError(f"Duplicate sample_id values in {phenotype}: {duplicates}")
    for reviewer_column in ["Reviewer A label", "Reviewer B label", "Adjudicated label"]:
        values = sheet[reviewer_column].astype(str).str.strip()
        if (values == "").any():
            raise ValueError(
                f"{phenotype}: {reviewer_column} is incomplete for "
                f"{int((values == '').sum())} record(s). Validation outputs were not generated."
            )
        invalid = sorted(set(values) - allowed_reference)
        if invalid:
            raise ValueError(f"{phenotype}: invalid values in {reviewer_column}: {invalid}")
    algorithm = sheet["algorithm_label"].astype(str).str.strip()
    invalid_algorithm = sorted(set(algorithm) - allowed_algorithm)
    if invalid_algorithm:
        raise ValueError(f"{phenotype}: invalid algorithm labels: {invalid_algorithm}")
    probability = pd.to_numeric(sheet["sampling_probability"], errors="coerce")
    if probability.isna().any() or ((probability <= 0) | (probability > 1)).any():
        raise ValueError(f"{phenotype}: sampling_probability must be numeric and in (0, 1].")


def validate_binary_sheet(sheet: pd.DataFrame, phenotype: str, n_bootstrap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    mapping_prediction = {"positive": 1, "negative": 0}
    rows: list[dict[str, object]] = []
    analysis_sheet = prepare_patient_balanced_frame(sheet)

    # Primary analysis: balanced clinician-adjudicated sample with equal record
    # weights. This reproduces the confusion-matrix estimates reported in the
    # manuscript. PPV and NPV are interpreted within the sampled algorithm strata.
    primary = analysis_sheet.loc[analysis_sheet["Adjudicated label"].isin(["Definite present", "Definite absent"])].copy()
    primary["reference_binary"] = primary["Adjudicated label"].map({"Definite present": 1, "Definite absent": 0})
    primary["predicted_binary"] = primary["algorithm_label"].map(mapping_prediction)
    primary["analysis_weight"] = 1.0
    primary = primary.dropna(subset=["reference_binary", "predicted_binary", "analysis_weight"])
    rows.extend(_binary_analysis_rows(
        primary, phenotype, "Primary definite-label balanced-sample analysis", n_bootstrap, seed
    ))

    # Sensitivity 1: apply inverse sampling-probability weights to estimate the
    # source frame represented by the locked stratified sample. These estimates
    # should be reported only when sampling probabilities are verified.
    weighted = primary.copy()
    weighted["analysis_weight"] = 1.0 / pd.to_numeric(weighted["sampling_probability"], errors="coerce")
    weighted = weighted.dropna(subset=["analysis_weight"])
    rows.extend(_binary_analysis_rows(
        weighted, phenotype, "Sensitivity: inverse-probability-weighted source-frame analysis",
        n_bootstrap, seed + 101,
    ))

    # Sensitivity 2: map adjudicated uncertainty to absence while excluding
    # insufficient-documentation assessments.
    uncertain_absent = analysis_sheet.loc[analysis_sheet["Adjudicated label"].isin([
        "Definite present", "Definite absent", "Uncertain"
    ])].copy()
    uncertain_absent["reference_binary"] = uncertain_absent["Adjudicated label"].map({
        "Definite present": 1, "Definite absent": 0, "Uncertain": 0,
    })
    uncertain_absent["predicted_binary"] = uncertain_absent["algorithm_label"].map(mapping_prediction)
    uncertain_absent["analysis_weight"] = 1.0
    uncertain_absent = uncertain_absent.dropna(
        subset=["reference_binary", "predicted_binary", "analysis_weight"]
    )
    rows.extend(_binary_analysis_rows(
        uncertain_absent, phenotype, "Sensitivity: uncertain treated as absent",
        n_bootstrap, seed + 202,
    ))

    agreement_values = agreement_summary(sheet, n_bootstrap=n_bootstrap, seed=seed + 303)
    agreement = pd.DataFrame([{
        "phenotype": phenotype,
        **agreement_values,
    }])
    return pd.DataFrame(rows), agreement

def _multiclass_metrics(data: pd.DataFrame, classes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    matrix = pd.DataFrame(0.0, index=classes, columns=classes)
    for _, row in data.iterrows():
        matrix.loc[row["Adjudicated label"], row["predicted_class"]] += float(row["analysis_weight"])
    rows = []
    for cls in classes:
        tp = matrix.loc[cls, cls]
        fp = matrix[cls].sum() - tp
        fn = matrix.loc[cls].sum() - tp
        precision = safe_ratio(tp, tp + fp)
        recall = safe_ratio(tp, tp + fn)
        f1 = safe_ratio(2 * precision * recall, precision + recall) if not (math.isnan(precision) or math.isnan(recall)) else math.nan
        rows.append({"class": cls, "precision": precision, "recall": recall, "F1": f1})
    macro_f1 = float(np.nanmean([row["F1"] for row in rows]))
    accuracy = safe_ratio(float(np.diag(matrix.to_numpy()).sum()), float(matrix.to_numpy().sum()))
    return pd.DataFrame(rows), matrix, macro_f1, accuracy


def validate_smoking_sheet(
    sheet: pd.DataFrame, n_bootstrap: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    classes = ["Current", "Former", "Never", "Unknown"]
    predicted_map = {"current": "Current", "former": "Former", "never": "Never", "unknown": "Unknown"}
    analysis_sheet = prepare_patient_balanced_frame(sheet)
    data = analysis_sheet.loc[analysis_sheet["Adjudicated label"].isin(classes)].copy()
    data["predicted_class"] = data["algorithm_label"].map(predicted_map)
    data["analysis_weight"] = 1.0
    class_metrics, matrix, macro_f1, accuracy = _multiclass_metrics(data, classes)

    bootstrap_rows: dict[str, dict[str, list[float]]] = {
        cls: {"precision": [], "recall": [], "F1": []} for cls in classes
    }
    macro_boot: list[float] = []
    accuracy_boot: list[float] = []
    for boot in iter_patient_cluster_bootstrap(data, n_bootstrap, seed):
        boot_metrics, _, boot_macro, boot_accuracy = _multiclass_metrics(boot, classes)
        for _, row in boot_metrics.iterrows():
            cls = str(row["class"])
            bootstrap_rows[cls]["precision"].append(float(row["precision"]))
            bootstrap_rows[cls]["recall"].append(float(row["recall"]))
            bootstrap_rows[cls]["F1"].append(float(row["F1"]))
        macro_boot.append(boot_macro)
        accuracy_boot.append(boot_accuracy)

    output_rows: list[dict[str, object]] = []
    for _, row in class_metrics.iterrows():
        cls = str(row["class"])
        item = {"phenotype": "smoking_status", "class": cls}
        for metric in ["precision", "recall", "F1"]:
            values = np.asarray(bootstrap_rows[cls][metric], dtype=float)
            item[metric] = float(row[metric])
            item[f"{metric}_ci_low"] = float(np.nanpercentile(values, 2.5))
            item[f"{metric}_ci_high"] = float(np.nanpercentile(values, 97.5))
        output_rows.append(item)
    macro_arr = np.asarray(macro_boot, dtype=float)
    accuracy_arr = np.asarray(accuracy_boot, dtype=float)
    output_rows.append({
        "phenotype": "smoking_status",
        "class": "Macro average",
        "precision": math.nan,
        "precision_ci_low": math.nan,
        "precision_ci_high": math.nan,
        "recall": accuracy,
        "recall_ci_low": float(np.nanpercentile(accuracy_arr, 2.5)),
        "recall_ci_high": float(np.nanpercentile(accuracy_arr, 97.5)),
        "F1": macro_f1,
        "F1_ci_low": float(np.nanpercentile(macro_arr, 2.5)),
        "F1_ci_high": float(np.nanpercentile(macro_arr, 97.5)),
    })
    agreement_values = agreement_summary(sheet, n_bootstrap=n_bootstrap, seed=seed + 404)
    agreement = pd.DataFrame([{"phenotype": "smoking_status", **agreement_values}])
    return pd.DataFrame(output_rows), agreement, matrix

def generate_validation_figure(performance: pd.DataFrame, output_path: Path) -> None:
    plot = performance.loc[(performance["analysis"] == "Primary definite-label balanced-sample analysis") & performance.metric.isin(["PPV", "sensitivity", "specificity", "F1"])].copy()
    plot["label"] = plot["phenotype"].str.replace("_", " ").str.title() + ": " + plot["metric"]
    y = np.arange(len(plot))
    fig, ax = plt.subplots(figsize=(9.0, max(4.5, 0.45 * len(plot) + 1.5)))
    ax.errorbar(
        plot.estimate, y,
        xerr=[
            np.clip(plot.estimate - plot.ci_low, 0, None),
            np.clip(plot.ci_high - plot.estimate, 0, None),
        ],
        fmt="o", color="#3B6FB6", ecolor="#3B6FB6", capsize=3, linewidth=1.2,
    )
    ax.set_yticks(y, plot.label)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Estimate (95% confidence interval)")
    ax.axvline(0.8, color="#C9C9C9", linestyle="--", linewidth=0.8)
    ax.axvline(0.9, color="#C9C9C9", linestyle=":", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(output_path, dpi=600, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# CLI workflows
# -----------------------------------------------------------------------------
def command_develop(args: argparse.Namespace) -> None:
    salt = os.environ.get("ROUTEA_HASH_SALT")
    if not salt:
        raise SystemExit("Set ROUTEA_HASH_SALT in the secure execution environment before running develop.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = build_development_dataset(Path(args.input), salt=salt)

    publish_columns = [
        "patient_id", "admission_id", "age_years", "sex", "height_cm", "weight_kg", "bmi", "adult",
        "asthma_structured", "asthma_hybrid_current", "asthma_high_specificity",
        "copd_structured", "copd_hybrid_current", "copd_high_specificity",
        "acute_exacerbation_structured", "acute_exacerbation_hybrid_current",
        "explicit_asthma_copd_coexistence_term", "smoking_status", "ever_smoking",
    ]
    df[publish_columns].to_csv(output_dir / "deidentified_development_flags.csv", index=False)

    audit = {
        "software_version": SOFTWARE_VERSION,
        "source_records": len(df),
        "unique_patients": int(df.patient_id.nunique()),
        "adult_records": int(df.adult.sum()),
        "valid_bmi_records": int(df.bmi.notna().sum()),
        "asthma_structured_records": int(df.asthma_structured.sum()),
        "asthma_hybrid_current_records": int(df.asthma_hybrid_current.sum()),
        "copd_structured_records": int(df.copd_structured.sum()),
        "copd_hybrid_current_records": int(df.copd_hybrid_current.sum()),
        "acute_exacerbation_structured_records": int(df.acute_exacerbation_structured.sum()),
        "acute_exacerbation_hybrid_current_records": int(df.acute_exacerbation_hybrid_current.sum()),
        "explicit_coexistence_term_records": int(df.explicit_asthma_copd_coexistence_term.sum()),
    }
    (output_dir / "aggregate_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    rng = np.random.default_rng(args.seed)
    samples = {
        "asthma": stratified_binary_sample(df, "asthma", "asthma_hybrid_current", rng),
        "copd": stratified_binary_sample(df, "copd", "copd_hybrid_current", rng),
        "acute_exacerbation": stratified_binary_sample(df, "acute_exacerbation", "acute_exacerbation_hybrid_current", rng),
        "explicit_coexistence": exhaustive_positive_binary_sample(
            df, "explicit_coexistence", "explicit_asthma_copd_coexistence_term", rng, negative_n=100
        ),
        "smoking_status": stratified_multiclass_sample(
            df, "smoking_status", "smoking_status", ["current", "former", "never", "unknown"], 60, rng
        ),
    }
    sample_dir = output_dir / "validation_samples"
    sample_dir.mkdir(exist_ok=True)
    for name, sample in samples.items():
        export_blinded_validation_csv(sample, sample_dir / f"{name}_reviewer_blinded.csv")
        text_fields = STRUCTURED_FIELDS + CURRENT_NOTE_FIELDS + HISTORY_FIELDS + ["个人史"]
        master_columns = ["sample_id", "target_phenotype", "patient_id", "admission_id", "age_years", "sex"] + text_fields + ["algorithm_label", "sampling_stratum", "sampling_probability"]
        master = sample[master_columns].copy()
        for field in text_fields:
            master[f"{field}_excerpt"] = master[field].map(redact_excerpt)
        master = master[["sample_id", "target_phenotype", "patient_id", "admission_id", "age_years", "sex"] + [f"{field}_excerpt" for field in text_fields] + ["algorithm_label", "sampling_stratum", "sampling_probability"]]
        master.to_csv(sample_dir / f"{name}_sampling_master.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(audit, indent=2))


def command_validate(args: argparse.Namespace) -> None:
    master_path = Path(args.master)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = pd.ExcelFile(master_path)
    sheet_mapping = {
        "Asthma": "asthma",
        "COPD": "copd",
        "Acute exacerbation": "acute_exacerbation",
        "Explicit coexistence": "explicit_coexistence",
        "Smoking status": "smoking_status",
    }
    performance_frames: list[pd.DataFrame] = []
    agreement_frames: list[pd.DataFrame] = []
    smoking_class_metrics = pd.DataFrame()
    smoking_matrix = pd.DataFrame()
    all_errors = []
    for sheet_name, phenotype in sheet_mapping.items():
        if sheet_name not in workbook.sheet_names:
            raise ValueError(f"Missing sheet in adjudication master: {sheet_name}")
        sheet = pd.read_excel(master_path, sheet_name=sheet_name, dtype=str, keep_default_na=False)
        required = ["sample_id", "patient_id", "algorithm_label", "sampling_stratum", "sampling_probability", "Reviewer A label", "Reviewer B label", "Adjudicated label"]
        missing = [column for column in required if column not in sheet.columns]
        if missing:
            raise ValueError(f"Missing columns in {sheet_name}: {missing}")
        validate_sheet_completeness(sheet, phenotype)
        if phenotype == "smoking_status":
            smoking_class_metrics, agreement, smoking_matrix = validate_smoking_sheet(sheet, args.bootstrap, args.seed)
            agreement_frames.append(agreement)
        else:
            performance, agreement = validate_binary_sheet(sheet, phenotype, args.bootstrap, args.seed)
            performance_frames.append(performance)
            agreement_frames.append(agreement)
        if "Error category" in sheet.columns:
            errors = sheet.loc[sheet["Error category"].astype(str) != "", ["Error category"]].copy()
            if len(errors):
                counts = errors["Error category"].value_counts().rename_axis("error_category").reset_index(name="records_n")
                counts.insert(0, "phenotype", phenotype)
                all_errors.append(counts)

    performance = pd.concat(performance_frames, ignore_index=True)
    agreement = pd.concat(agreement_frames, ignore_index=True)
    performance.to_csv(output_dir / "validation_performance.csv", index=False)
    agreement.to_csv(output_dir / "interrater_agreement.csv", index=False)
    if len(smoking_class_metrics):
        smoking_class_metrics.to_csv(output_dir / "smoking_class_metrics.csv", index=False)
        smoking_matrix.to_csv(output_dir / "smoking_balanced_confusion_matrix.csv")
    error_table = pd.concat(all_errors, ignore_index=True) if all_errors else pd.DataFrame(columns=["phenotype", "error_category", "records_n"])
    error_table.to_csv(output_dir / "validation_error_taxonomy.csv", index=False)
    generate_validation_figure(performance, output_dir / "Figure_6_validation_performance.png")

    # Human-readable insertion guide for the manuscript. This file contains
    # aggregate metrics only and can be used to replace the red placeholders.
    insertion_lines = [
        "Validation results insertion guide",
        "Generated from the completed adjudication master; verify every value against the CSV outputs before submission.",
        "",
    ]
    primary = performance.loc[
        performance["analysis"] == "Primary definite-label balanced-sample analysis"
    ].copy()
    phenotype_names = {
        "asthma": "Asthma",
        "copd": "COPD",
        "acute_exacerbation": "Acute asthma exacerbation",
        "explicit_coexistence": "Explicit asthma-COPD coexistence terminology",
    }
    for phenotype, display in phenotype_names.items():
        block = primary.loc[primary["phenotype"] == phenotype].set_index("metric")
        if block.empty:
            continue
        parts = []
        for metric in ["PPV", "NPV", "sensitivity", "specificity", "F1", "accuracy"]:
            if metric in block.index:
                row = block.loc[metric]
                parts.append(
                    f"{metric} {row['estimate']:.3f} (95% CI {row['ci_low']:.3f}-{row['ci_high']:.3f})"
                )
        agr = agreement.loc[agreement["phenotype"] == phenotype]
        if len(agr):
            parts.append(f"raw agreement {agr.iloc[0]['raw_agreement']:.3f}")
            parts.append(f"Cohen kappa {agr.iloc[0]['cohen_kappa']:.3f} (95% CI {agr.iloc[0]['cohen_kappa_ci_low']:.3f}-{agr.iloc[0]['cohen_kappa_ci_high']:.3f})")
        insertion_lines.append(display + ": " + "; ".join(parts) + ".")
    if len(smoking_class_metrics):
        macro = smoking_class_metrics.loc[smoking_class_metrics["class"] == "Macro average"]
        smoking_parts = []
        if len(macro):
            smoking_parts.append(f"overall accuracy {macro.iloc[0]['recall']:.3f}")
            smoking_parts.append(f"macro F1 {macro.iloc[0]['F1']:.3f}")
        agr = agreement.loc[agreement["phenotype"] == "smoking_status"]
        if len(agr):
            smoking_parts.append(f"raw agreement {agr.iloc[0]['raw_agreement']:.3f}")
            smoking_parts.append(f"Cohen kappa {agr.iloc[0]['cohen_kappa']:.3f} (95% CI {agr.iloc[0]['cohen_kappa_ci_low']:.3f}-{agr.iloc[0]['cohen_kappa_ci_high']:.3f})")
        insertion_lines.append("Smoking status: " + "; ".join(smoking_parts) + ".")
    if len(error_table):
        top_errors = error_table.sort_values("records_n", ascending=False).head(8)
        insertion_lines.extend(["", "Most frequent error categories:"])
        insertion_lines.extend(
            f"- {row.phenotype}: {row.error_category} ({int(row.records_n)})"
            for row in top_errors.itertuples(index=False)
        )
    (output_dir / "validation_manuscript_insertions.txt").write_text(
        "\n".join(insertion_lines) + "\n", encoding="utf-8"
    )

    summary = {
        "software_version": SOFTWARE_VERSION,
        "validation_complete": True,
        "binary_performance_rows": len(performance),
        "agreement_rows": len(agreement),
        "smoking_class_rows": len(smoking_class_metrics),
        "error_categories_rows": len(error_table),
        "note": "Primary metrics describe the balanced validation sample; weighted estimates are sensitivity analyses. All outputs are aggregate, and source-language excerpts and direct identifiers are not exported.",
    }
    (output_dir / "validation_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Route A respiratory EHR phenotype development and validation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    develop = subparsers.add_parser("develop", help="Build de-identified flags and validation samples")
    develop.add_argument("--input", required=True, help="Source XLSX workbook")
    develop.add_argument("--output-dir", required=True, help="Output directory")
    develop.add_argument("--seed", type=int, default=20260822)
    develop.set_defaults(func=command_develop)

    validate = subparsers.add_parser("validate", help="Analyze completed clinician-adjudication workbook")
    validate.add_argument("--master", required=True, help="Completed adjudication master XLSX")
    validate.add_argument("--output-dir", required=True, help="Output directory")
    validate.add_argument("--bootstrap", type=int, default=2000)
    validate.add_argument("--seed", type=int, default=20260822)
    validate.set_defaults(func=command_validate)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
