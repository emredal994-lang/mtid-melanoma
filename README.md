# Vascular-Myeloid Priming Collapse and a Dual Cytolytic Shield Characterize Immune-Silent Cutaneous Melanoma

**Author:** Emre Dal  
**Affiliation:** Department of Pathology, Temple University Hospital, Philadelphia, Pennsylvania, USA

## Overview

This repository provides the Python and R analysis code, curated cohort-level summary tables, and figure-generation inputs for the cutaneous melanoma morpho-transcriptomic immune discordance (MTID / MITC) study.

Across 1,177 cutaneous melanoma profiles from 1,015 unique patients (diagnostic and frozen TCGA-SKCM, external primary CPTAC-CM, five untreated GEO cohorts, and five pre-treatment immune-checkpoint inhibition trials), 65 archival FFPE methylation biopsies (`GSE175699`), 12 human melanoma Visium spatial transcriptomics slides (`32,264` spots), three single-cell atlases (`23,923` deduplicated unique cells), and 31 TCGA cancers (`30` solid tumors plus acute myeloid leukemia; `10,239` tumors), this codebase reproduces:

1. Fixed-weight CONCH ViT-B-16 computational pathology lymphocyte scoring (`K = 32` spatial tiles per slide, inverse temperature `20.0`) and prompt-paraphrase stability analyses across 469 whole-slide H&E images (`tifffile` for TCGA SVS and `pydicom` for CPTAC DICOM pyramids).
2. Sample-median normalization removing cross-cohort RNA library offsets across 14,070 shared protein-coding genes.
3. Structured ten-criteria biological validation comparing the 20-gene Two-Axis microenvironmental circuit against five canonical immune-exclusion pathways.
4. Locked RNA-free six-locus DNA methylation baseline overall survival validation in 59 independent frozen TCGA-SKCM biopsies and boundary evaluation in 65 unselected archival FFPE immunotherapy biopsies (`GSE175699`).
5. Tri-compartment spatial neighborhood mediation across 12 Visium slides and deduplicated single-cell lineage and five-state CD8+ T-cell decomposition distinguishing unprimed, non-exhausted lymphocytes from terminally exhausted cells.
6. Upstream Gide 2019 clinical progression-free survival (PFS) integrity auditing, audited two-trial PFS validation (`Liu 2019` + `Van Allen 2015`, `n = 156` all-comers / `n = 78` bulk T-cell-infiltrated), three-stratum melanoma lineage sensitivity models, five-trial leave-one-cohort-out cross-validation (LOCO-CV) for overall survival, exploratory Uno IPCW decision curve analysis, and anti-PD-1 monotherapy specificity benchmarks against TIDE, Bagaev MFP, PD-L1, TMB, CD8 density, and interferon-gamma GEP.
7. Tumor-intrinsic 17-gene Dual Cytolytic Shield and anchor-free 13-gene ablation analyses across bulk, spatial, methylation, copy-number, single-cell (`n = 2,018` pure malignant cells), and paired longitudinal immunotherapy biopsies (`n = 58` unique patients).

## Repository Structure

- `scripts/` - Python 3.12 and R 4.5 (`survival`) analysis pipelines (`01` through `09`), figure-generation scripts (`Figures 1-6` and `Supplementary Figures S1-S2`), `scripts/README.md`, and `scripts/environment_manifest.txt`.
- `data/` - 32 curated cohort-level summary CSV tables and `data/figure_inputs/` (serialized intermediate plotting inputs for figure regeneration).
- `CITATION.cff` - Structured citation metadata.
- `LICENSE` - MIT License.

## Public Primary Data Accessions

Raw primary patient-level datasets are publicly accessible from their primary repositories:

- **NCI Genomic Data Commons (GDC):** TCGA-SKCM (including diagnostic and frozen whole-slide H&E images), CPTAC-CM, TCGA PanCanAtlas
- **NCI Proteomic Data Commons (PDC):** CPTAC-CM proteomics
- **The Cancer Imaging Archive (TCIA):** CPTAC-CM whole-slide H&E images (`https://doi.org/10.7937/K9/TCIA.2018.ODU24GZE`) and TCGA-SKCM imaging collections
- **cBioPortal:** Liu 2019, Gide 2019, Van Allen 2015
- **NCBI GEO:** `GSE65904`, `GSE54467`, `GSE19234`, `GSE22153`, `GSE22154`, `GSE78220`, `GSE91061`, `GSE115978`, `GSE120575`, `GSE72056`, `GSE175699`, `GSE316760`, `GSE300445`, `GSE320041`

## Reproducing Figures

```bash
python3 scripts/06_generate_main_figures_1_3_4_5.py
python3 scripts/07_generate_fig6_dual_cytolytic_shield.py
python3 scripts/08_generate_supp_figures_S1_S2.py
```

See `scripts/README.md` for full pipeline documentation and `scripts/environment_manifest.txt` for exact Python 3.12 and R 4.5 package versions and statistical backends.

## License

Released under the MIT License (see `LICENSE`).
