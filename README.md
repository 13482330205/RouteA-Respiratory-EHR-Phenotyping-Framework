# Route A respiratory EHR phenotyping code

Current software version: **1.2.0**.

Reported production validation environment: **Python 3.11.4**, **pandas 2.0.3**, **NumPy 1.24.3**, and **scikit-learn 1.3.0**. The supplied script calculates the reported metrics directly and does not require scikit-learn at runtime, but the package retains the reported production environment for provenance.

This repository package supports development and clinician-adjudicated validation of source-aware rule-based phenotypes for asthma, chronic obstructive pulmonary disease (COPD), acute asthma exacerbation, explicit asthma-COPD coexistence terminology, and smoking status in Chinese-language inpatient electronic health records.

## Secure development run

Set a private salt in the approved institutional environment. Never commit the production salt.

```bash
export ROUTEA_HASH_SALT="replace-with-a-long-private-random-value"
python RouteA_analysis_and_validation_revised.py develop \
  --input "/secure/path/source.xlsx" \
  --output-dir "/secure/path/routeA_development"
```

The source workbook must contain a worksheet named `Data` and the required source columns listed in the script. The command writes only de-identified flags, aggregate audit results, and blinded validation samples. On the full 19,612-record source extract, runtime may exceed 10 minutes depending on storage and processor speed.

## Clinical validation workflow

1. Reviewer A and Reviewer B independently complete the blinded workbooks.
2. The study statistician transfers the two label columns to the adjudication master without changing excerpts or sample identifiers.
3. For reviewer-agreed definite records, copy the consensus label into the `Adjudicated label` column. A third respiratory clinician adjudicates every disagreement and every uncertain or insufficient label. The final-label column must be complete for every record.
4. Save the completed file as `RouteA_validation_Adjudication_Master_completed.xlsx`.
5. Run:

```bash
python RouteA_analysis_and_validation_revised.py validate \
  --master "RouteA_validation_Adjudication_Master_completed.xlsx" \
  --output-dir "validation_results" \
  --bootstrap 2000
```

The validation command fails closed if required reviewer or adjudication labels are blank, outside the allowed label set, or inconsistent with the locked sample identifiers, algorithm strata, or sampling probabilities. The primary output uses equal record weights in the prespecified patient-balanced validation sample, matching the confusion-matrix estimates reported in the manuscript. It also produces an inverse-probability-weighted source-frame sensitivity analysis and a sensitivity analysis that maps uncertain labels to absence. Confidence intervals use 2,000 patient-cluster bootstrap replicates and preserve multiplicity when a patient cluster is selected more than once. Outputs include binary performance estimates, class-specific smoking precision/recall/F1 with bootstrap intervals, macro F1, overall accuracy, raw reviewer agreement, Cohen kappa with bootstrap intervals, a balanced smoking confusion matrix, an error taxonomy, a manuscript-insertion guide, and the validation-performance figure. Repeated explicit-coexistence positives remain available for qualitative error analysis but are collapsed to one randomly ordered record per patient within each algorithm stratum for patient-balanced performance estimation. The command does not export source clinical text or direct identifiers.

## Reproducibility test

`synthetic_source_example.xlsx` is a fully synthetic workbook with the required schema. It may be used to test the development command without access to clinical data.

## Repository release before submission

Create a tagged release, archive it in Zenodo, and replace the manuscript placeholder with the resulting DOI. Include only:

- the analysis script;
- the English rule dictionary;
- the synthetic source example;
- aggregate output tables;
- environment requirements; and
- documentation.

Use the MIT License if approved by the institution, and record the verified repository URL and Zenodo DOI in the manuscript before submission.

Do not upload raw EHR data, reviewer workbooks, source-language clinical excerpts, direct identifiers, or the private hash salt.
