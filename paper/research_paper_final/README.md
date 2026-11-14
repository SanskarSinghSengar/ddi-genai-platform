# DDI research paper project

IEEE conference paper source and assets for “Beyond Molecular Structure: A Comparative Multitask Framework for Drug–Drug Interaction Prediction Using Molecular and Pharmacological Information.” The project is self-contained for Overleaf. The evidence inventory and numerical provenance are under `evidence/`; plots and diagrams are in `figures/`; tabular source data are in `tables/`.

## Compile

Upload `DDI_Research_Paper_Overleaf.zip` to Overleaf and select `main.tex` as the main document. The project uses IEEEtran and pdfLaTeX-compatible figures. The verified eight-page build is `output/research_paper.pdf`. Locally, run `compile.bat` on Windows or `compile.sh` on Linux/macOS. LaTeX must have IEEEtran installed.

## Scientific scope

Results are grouped five-fold out-of-fold validation results on the 15,284-row training set. The official 3,974-row test set was not evaluated or used to create figures. The five-fold grouping prevents the exact unordered raw-SMILES drug pair from crossing folds; it does not test generalization to unseen drugs. P1 is the single archived Molecular GNN + Pharmacology result; duplicate R1 is excluded. PRR is a reporting-disproportionality statistic, not clinical probability or causal risk.

## Limitations of available evidence

The selected comparison package includes component predictions but model-specific per-class score export and full hyperparameter records are incomplete for some classical methods. Related work is summarized only where primary bibliographic records were verified; heterogeneous published metrics are not ranked against our OOF scores. See `evidence/validation_report.md` for the build and page-review record.
