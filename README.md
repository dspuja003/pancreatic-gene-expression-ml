# Machine-learning classification of pancreatic tumour vs non-tumour tissue from gene expression

Classifiers trained on a public pancreatic ductal adenocarcinoma (PDAC) microarray series (GEO GSE183795)
and tested on a second, independent series (GEO GSE28735). Everything here can be rerun from the raw GEO files
in `data/raw/`.

## Data

| Role | GEO series | Publication (PMID) | Platform | Samples |
|---|---|---|---|---|
| Training and cross-validation | [GSE183795](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE183795) | 36426859 | Affymetrix Human Gene 1.0 ST (GPL6244) | 139 tumour, 105 non-tumour (102 adjacent non-tumour, 3 normal pancreas), 159 patients |
| External test | [GSE28735](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE28735) | 22363658 | Affymetrix Human Gene 1.0 ST (GPL6244) | 45 tumour, 45 matched adjacent non-tumour |

Data are from NCBI GEO (see the [NCBI disclaimer and copyright notice](https://www.ncbi.nlm.nih.gov/home/about/policies/)).
19,054 genes are shared between the two series.

## Method

1. `scripts/01_prepare_data.py`: reads the deposited expression matrices, converts the GSE28735 probe sets to gene symbols with the GPL6244 annotation (highest-mean probe per gene), reads sample labels (tumour = 1, non-tumour = 0), and assigns each sample to a patient (tumour and adjacent tissue from one patient share an ID).
2. `scripts/02_cross_validation.py`: five models compared by 5 x repeated 5-fold stratified cross-validation, grouped by patient so that paired samples never fall on both sides of a split. In each training fold the 200 genes with the highest ANOVA F score are selected, and the model is fitted on those genes. Expression is z-scored per gene within each series.
   - Logistic regression (L2), logistic regression (L1), SVM (RBF), random forest (500 trees), gradient boosting
3. `scripts/03_external_validation_and_figures.py`: the models are fitted on all of GSE183795 and applied to GSE28735, with a 95% bootstrap interval for AUC, plus the figures and the gene table.

Run order: `bash run_all.sh` (about 5 minutes on 2 CPU cores).

## Results

### Cross-validation on GSE183795 (25 folds per model, mean ± SD)

| Model | ROC AUC | Accuracy | Balanced accuracy | F1 |
|---|---|---|---|---|
| Logistic regression (L2) | 0.903 ± 0.033 | 0.821 ± 0.041 | 0.820 ± 0.045 | 0.840 ± 0.034 |
| Logistic regression (L1) | 0.900 ± 0.030 | 0.790 ± 0.041 | 0.796 ± 0.043 | 0.803 ± 0.042 |
| Random forest | 0.884 ± 0.039 | 0.804 ± 0.046 | 0.805 ± 0.049 | 0.823 ± 0.042 |
| Gradient boosting | 0.881 ± 0.045 | 0.793 ± 0.056 | 0.790 ± 0.059 | 0.817 ± 0.048 |
| SVM (RBF) | 0.879 ± 0.038 | 0.813 ± 0.051 | 0.811 ± 0.057 | 0.835 ± 0.043 |

Logistic regression (L2) had the highest cross-validated AUC and is the primary model.

### External test on GSE28735 (90 samples)

| Model | ROC AUC (95% CI) | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| Logistic regression (L2) | 0.963 (0.919-0.995) | 0.889 | 0.911 | 0.867 |
| Logistic regression (L1) | 0.953 (0.902-0.990) | 0.878 | 0.889 | 0.867 |
| SVM (RBF) | 0.951 (0.903-0.987) | 0.867 | 0.911 | 0.822 |
| Random forest | 0.977 (0.948-0.997) | 0.911 | 0.933 | 0.889 |
| Gradient boosting | 0.982 (0.957-0.999) | 0.933 | 0.956 | 0.911 |

For the primary model the confusion matrix on GSE28735 is 39 true non-tumour, 6 false tumour, 4 missed tumour and 41 true tumour (`figures/fig4_confusion_matrix_external.png`).

### Genes

`results/logistic_model_genes.csv` lists the 200 genes used by the final logistic model with their tumour-minus-non-tumour mean difference in both series. All 200 change in the same direction in GSE28735 as in GSE183795, and 98 of them were selected in all 25 training folds. Genes with the largest differences include LAMC2, LAMB3, AHNAK2, KRT19, ITGA2 and GALNT5 (higher in tumour) and MYRIP, BTG2, AOX1, SDK1 and TTN (lower in tumour). Classic markers behave as expected, for example POSTN, S100P and MMP11 are higher in tumour and PNLIP, CELA3A, CPA1 and PRSS1 are lower.

### Figures

| File | Content |
|---|---|
| `figures/fig1_pca.png` | PCA of both series |
| `figures/fig2_model_comparison_cv.png` | Per-fold AUC for the five models |
| `figures/fig3_roc.png` | ROC curves, cross-validation and external test |
| `figures/fig4_confusion_matrix_external.png` | Confusion matrix on GSE28735 |
| `figures/fig5_top_genes.png` | Genes with the largest tumour/non-tumour differences |

## Notes on interpretation

- The comparison is tumour versus adjacent non-tumour pancreatic tissue (plus three normal pancreas arrays), not tumour versus healthy individuals.
- Expression is z-scored within each series, so the external test uses its own gene means and SDs.
- The two series use the same array platform. The AUC interval for the external test is a sample-level bootstrap and does not account for the 45 tumour/non-tumour pairs.
- The primary model was chosen from the cross-validation results, before the external test was run.
- Model weights of the logistic regression are spread over many correlated genes, so single coefficients should not be read as individual gene effects. The gene table therefore reports mean differences.

## Repository layout

```
data/raw/        deposited GEO files (expression matrices, GPL6244 annotation, sample metadata)
data/processed/  gene-level matrices and sample sheets
scripts/         01 prepare, 02 cross-validation, 03 external validation and figures
results/         metric tables, out-of-fold probabilities, predictions, gene tables
figures/         PNG figures
```

## Requirements

Python 3.11+ with the packages in `requirements.txt` (versions used: scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2).

## Licence

MIT, see `LICENSE`. The GEO data remain subject to the terms of the original depositors and NCBI.
