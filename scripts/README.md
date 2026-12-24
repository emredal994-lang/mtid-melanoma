# Analysis and Figure Generation Pipeline

**Study:** *Vascular-Myeloid Priming Collapse and a Dual Cytolytic Shield Characterize Immune-Silent Cutaneous Melanoma*  
**Author:** Emre Dal, Department of Pathology, Temple University Hospital, Philadelphia, Pennsylvania, USA

This directory contains the Python 3.12 and R 4.5 (`survival`) computational pathology, multi-omic integration, spatial transcriptomics, single-cell RNA sequencing, pan-cancer, CRISPR audit, immunotherapy benchmarking, and figure-generation scripts for the cutaneous melanoma morpho-transcriptomic immune discordance (MTID / MITC) study.

## Script Execution Order

1. `01_extract_conch_tcga_wsi.py` - Pretrained, fixed-weight CONCH ViT-B-16 `K = 32` spatial tile extraction and zero-shot histologic lymphocyte scoring on diagnostic FFPE (`n = 237`) and flash-frozen (`n = 154`) TCGA-SKCM whole-slide images via `tifffile` HTTP byte-range streaming.
2. `02_extract_conch_cptac_wsi.py` - Pretrained, fixed-weight CONCH ViT-B-16 `K = 32` tile extraction and zero-shot scoring on external primary CPTAC-CM (`n = 78`) DICOM whole-slide images via `pydicom`.
3. `03_multimodal_survival_and_mechanisms.py` - GDC STAR-TPM harmonization, exact Heinze-Schemper Jeffreys-prior Firth penalized Cox regression in Python (`scipy` + `numpy`), nested Cox survival benchmarks, somatic WES/CNA analysis, and anti-PD-1 cohort modeling.
4. `04_purity_dnam_competing_risks_audit.py` - SNP-array ABSOLUTE tumor purity and Illumina 450k DNA methylation leukocyte fraction integration, anatomic-site subgroup models, melanoma disease-specific survival (DSS) and patient-clustered Fine-Gray competing risks via R `survival::finegray()` + `coxph(id=...)`, `m = 20` chained-equation multiple imputation in Python (`scikit-learn IterativeImputer` + `BayesianRidge`), non-overlapping frozen TCGA-SKCM survival, Firth random-effects meta-analysis, IFN-gamma-conditioned MHC-I/II residual models, and BH-FDR somatic testing.
5. `04b_conch_prompt_paraphrase_ablation.py` - CONCH ViT-B-16 text-prompt paraphrase sensitivity analysis across all 469 slide bags (`TCGA-DX 237`, `TCGA-TS 154`, `CPTAC-CM 78`), benchmarked against 450k DNA methylation leukocyte fraction, ABSOLUTE tumor purity, and TCGA pathologist lymphocyte percentages.
6. `05_generate_fig2_calibrated_histology.py` - Generator for Main Figure 2 (`fig2_representative_conch_histology`), rendering calibrated whole-slide H&E overviews and ~20x high-power fields across all MTID quadrants alongside slide-level CONCH, cytolytic RNA, purity, leukocyte methylation, Two-Axis, and Dual Cytolytic Shield metrics.
7. `06_generate_main_figures_1_3_4_5.py` - Generator for Main Figures 1, 3, 4, and 5 (`fig1_study_overview_and_circuit`, `fig3_clinical_survival_and_meta`, `fig4_multiomic_mechanism_proof`, `fig5_spatial_circuit_and_ici_translation`) using clean two-trial PFS and verified multi-omic inputs.
8. `07_generate_fig6_dual_cytolytic_shield.py` - Generator for Main Figure 6 (`fig6_tumor_immunology_undiscovery`).
9. `08_generate_supp_figures_S1_S2.py` - Generator for Supplementary Figures S1 and S2 (`figS1_cohort_qc_and_ici_validation`, `figS2_mechanism_pancancer_and_utility`) reflecting the Gide 2019 PFS corruption audit and clean two-trial PFS benchmarks.
10. `09_clean_pfs_and_lineage_audit.py` - Upstream Gide 2019 PFS event-encoding audit, clean two-trial PFS evaluation (`Liu 2019` + `Van Allen 2015`, `n = 156` all-comers / `n = 78` bulk T-cell-rich), TIDE (`tidepy`) and Bagaev MFP head-to-head benchmarking, and three-stratum melanoma lineage Cox sensitivity audit (`data/ici_clean_pfs_and_lineage_audit.csv`, `data/figure_inputs/clean_pfs_and_revision_audit.json`).

All active data-figure scripts (`06`, `07`, `08`) read relative inputs directly from `../data/` and `../data/figure_inputs/` and write 300 DPI PNG and vector SVG pairs to `../assets/`.

## Curated Data Archive (`../data/`)

Contains 32 cohort-level summary CSV tables covering TCGA-SKCM (diagnostic and frozen), CPTAC-CM, five untreated GEO melanoma cohorts, 12 human melanoma Visium slides, three deduplicated scRNA-seq atlases, five pre-treatment ICI trials plus 58 paired longitudinal biopsies, clean PFS and melanoma lineage sensitivity tables, 31 TCGA PanCanAtlas cancers, and seven CRISPR killing screens, alongside serialized figure inputs in `../data/figure_inputs/`.

## Software Environment

Exact Python 3.12 and R 4.5 package versions, WSI decoding libraries, CONCH checkpoint SHA-256 hash, and statistical backend attribution are listed in `environment_manifest.txt`.
