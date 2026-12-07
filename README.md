# GeneMetabolitePipeline

A machine learning pipeline that nominates candidate substrates of mitochondrial carrier
proteins of the SLC25 family by mining genome-wide association studies (GWAS) of plasma
metabolites.

For a given gene, the pipeline harmonizes metabolite GWAS summary statistics from the METSIM
and CLSA cohorts, maps variants to genes, engineers a set of features for every
gene–metabolite pair (direct association statistics plus chemical- and reaction-network
context) and trains a tree-ensemble regression model that ranks all metabolites by their
predicted association with the locus. It was developed to investigate the liver-specific
orphan carrier **SLC25A47**, and was also applied to **SLC25A1** and **SLC25A45**, two
carriers whose substrates are established, as positive controls.

## Table of contents

- [How the pipeline works](#how-the-pipeline-works)
- [Requirements](#requirements)
- [Input data](#input-data)
- [Configuration](#configuration)
- [Running the pipeline](#running-the-pipeline)
- [Outputs](#outputs)
- [Computational cost](#computational-cost)
- [Citation](#citation)
- [License](#license)

## How the pipeline works

The pipeline is organized as a sequence of scripts, each run on its own and each consuming the
output of the previous one. All intermediate and final files are written to the working
directory configured in `constants.py` (see [Configuration](#configuration)).

| Script | What it does |
| --- | --- |
| `step01_phenotypesMETSIMCLSA.py` | Normalizes the METSIM and CLSA summary statistics to a common schema (`SNP`, `CHR`, `BP`, `A1`, `A2`, `BETA`, `SE`, `P`, `FRQ`, `metabolite_id`) and attaches the metabolite name to each file. CLSA files are matched to their trait through the GWAS Catalog YAML metadata. |
| `step02_mapSNPtoGenes.py` | Builds gene windows from the Ensembl GRCh37.75 annotation, extending **±15 kb** beyond each gene's boundaries, and assigns every variant to the genes whose window contains it (`pyranges`). |
| `step03_features_gwas.py` | Aggregates the variants of each (gene, metabolite) pair into the *direct* features: smallest and second smallest p-value, number of variants with p < 5 × 10⁻⁸, largest absolute effect size, and number of variants tested. |
| `step04_features_chemical_neighbors.py` | Maps metabolite names to HMDB identifiers and SMILES through a MetaboAnalyst export, then computes *chemical-neighbor* features over two graphs: STRUCT (Tanimoto similarity of RDKit fingerprints) and CLASS (shared chemical class). |
| `step05_features_reaction.py` | Builds a metabolite graph from the Recon3D genome-scale reconstruction, where two metabolites are neighbors if they take part in a common reaction, and computes the *reaction-neighbor* features. Produces the complete feature table. |
| `step06_random_forest.py` | Trains the model for one gene. Target: `y = -log10(direct_min_p)`; `direct_min_p` is therefore excluded from the predictors, leaving 15 features. Random 80/20 split, XGBoost with early stopping; writes the ranking of all metabolites and the gain-based feature importance. |
| `step07_diagnostic_checks.py` | Four diagnostics: coverage of the reaction features, full model versus network-only model, per-row contribution of the network features, and stability of the metabolite ranking when the direct features are removed. |
| `step08_cross_validation.py` | 5-fold cross-validation of the full model (15 features) and of the network-only model (12 features), with out-of-fold predictions and the summary of R² and RMSE across folds. |
| `step09_final_comparison_and_predictions.py` | Compares the top 20 metabolites of the single-split model with those of the cross-validated model and writes the final candidate list. |

Despite its file name, `step06_random_forest.py` trains a **tree-ensemble model implemented
with XGBoost**; the name is kept for continuity with earlier versions of the code.
`pipeline.py` is a placeholder for a future single entry point and is currently empty.

## Requirements

Python 3.12 and the packages listed in `requirements.txt`:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Steps 06 to 08 use XGBoost with `device="cuda"`. On a machine without a CUDA GPU, set
`"device": "cpu"` in `build_params()` of `step06_random_forest.py`; nothing else changes.

## Input data

None of the input data is redistributed here. The following files must be downloaded and
placed in the working directory before running the pipeline.

| Data | Source |
| --- | --- |
| METSIM metabolite GWAS summary statistics (1,391 plasma metabolites, 6,136 Finnish men) | METSIM Metabolomics PheWeb, <https://pheweb.org/metsim-metab/> |
| CLSA metabolite GWAS summary statistics (accessions GCST90199621–GCST90201020) | GWAS Catalog, <https://www.ebi.ac.uk/gwas/> and its FTP server |
| Gene annotation, GRCh37/hg19 | Ensembl release 75, `Homo_sapiens.GRCh37.75.gtf` |
| Metabolite identifier mapping | MetaboAnalyst name-map export, saved as `metaboanalyst_name_map_full.csv` |
| Genome-scale metabolic reconstruction | Recon3D, saved as `Recon3D.json` |
| Metabolite annotations | Human Metabolome Database (HMDB), `hmdb_metabolites.xml` |

## Configuration

Paths are set at the top of the scripts rather than passed on the command line.

- `constants.py` defines `BASE_WORKING_DIRECTORY_CIBCB2026_C`, the main working directory
  (default `C:\Temp\CIBCB 2026\`), and the names of every intermediate file derived from it.
- `step01_phenotypesMETSIMCLSA.py` defines a second directory,
  `BASE_WORKING_DIRECTORY_CIBCB2026_D` (default `D:\Temp\CIBCB 2026\`), used for the raw
  summary statistics and for the gene annotation. The two directories were kept on separate
  drives for space reasons and may point to the same folder.

Both must be adjusted before the first run. The gene under study is selected through
`GENE_TARGET` in `step06_random_forest.py`, which steps 07 to 09 import from there.

## Running the pipeline

Run the scripts in order, from the project folder:

```bash
python step01_phenotypesMETSIMCLSA.py
python step02_mapSNPtoGenes.py
python step03_features_gwas.py
python step04_features_chemical_neighbors.py
python step05_features_reaction.py
```

Steps 01 to 05 build the complete feature table and are run once. Steps 06 to 09 are run once
per gene: set `GENE_TARGET` in `step06_random_forest.py`, then

```bash
python step06_random_forest.py
python step07_diagnostic_checks.py
python step08_cross_validation.py
python step09_final_comparison_and_predictions.py
```

## Outputs

Steps 01 to 05 produce the feature table
`gene_met_gwas_features_chemical_reaction_complete.parquet`, which holds one row per
gene–metabolite pair (152,655,298 rows for the full set of genes and metabolites).

Steps 06 to 09 write, with `<gene>` the lower-cased target gene:

| File | Content |
| --- | --- |
| `<gene>_xgb_predictions.csv` | All metabolites of the gene, ranked by predicted score |
| `<gene>_xgb_feature_importance.csv` | Gain-based importance of the 15 features |
| `<gene>_features.parquet`, `<gene>_y.srz`, `<gene>_model.srz` | Feature matrix, target and fitted model |
| `<gene>_xgb_5fold_cv_oof.csv` | Out-of-fold predictions of the cross-validated model |
| `<gene>_xgb_5fold_cv_summary.csv` | R² and RMSE per fold, full model and network-only model |
| `<gene>_top20_cv.csv` | Top 20 candidate metabolites of the cross-validated ranking |

## Computational cost

Acquiring, decompressing and harmonizing the summary statistics (more than 3.5 TB of text)
takes two to four days and is by far the dominant cost; the feature tables that follow occupy
several hundred GB. Training and evaluating the model for one gene, diagnostic checks
included, takes seconds. The published results were produced on a workstation with an AMD
Ryzen 9 9950X3D, 128 GB of RAM, a PCIe 5.0 NVMe SSD and an NVIDIA RTX 5090.

## Citation

If you use this code, please cite:

> V. Quadrotta, N. S. Hadjidimitriou, A. Incremona, F. Polticelli, D. Toti.
> *Machine learning-guided discovery of SLC25A47 substrates from metabolite genome-wide
> association studies.* Proceedings of the 2026 IEEE Conference on Computational Intelligence
> in Bioinformatics and Computational Biology (CIBCB), 2026.

## License

Released under the MIT License; see [LICENSE](LICENSE).
