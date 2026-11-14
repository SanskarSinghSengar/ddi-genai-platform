# Final validation report

## Completed checks

- Read selected comparison manifest, common metrics, report, and component-run records.
- Confirmed five model configurations and excluded duplicate R1.
- Compared claimed dataset supports to saved severity supports: Major 4,086; Minor 630; Moderate 10,568. Exported class-wise scores for all five models from the saved pooled metric record.
- Used saved OOF predictions and saved metric artifacts, never official test outputs.
- Reused previously generated MLP figures only with their explicit MLP attribution; added P1 confusion matrices directly from its saved OOF confusion matrix record.
- Traced P1 architecture claims to implementation and archived source manifest.
- Recorded missing evidence and excluded unavailable efficiency metrics.
- Reviewed generated architecture figure visually; source output was regenerated after correcting crowded layout.
- Prepared references.bib with DOI/publisher links and documented metadata gaps in `literature_audit.md`.

## Build and publication audit

- Installed MiKTeX after approval; compiled with pdfLaTeX and BibTeX. Final artifact: `output/research_paper.pdf`, 8 pages, US Letter, 642,570 bytes.
- Resolved citations and references over the final passes. Three references have author fields omitted where accessible primary metadata did not provide names; they are documented in `literature_audit.md`. BibTeX emits empty-author warnings for those records but produces entries with verified title and publication metadata. Do not infer authors from this draft.
- Rendered and visually reviewed all eight pages, including the author block, diagrams, tables, confusion matrices, plots, and references. Corrected the author block and pooled metrics table width during review.
- Final LaTeX log has no unresolved references, missing graphics, or overfull box warnings. MiKTeX prints an informational notice that updates have not been checked.

No statistical significance claims are made. Fold means/standard deviations are descriptive. The user's listed P1 precision value was verified as 0.7710708574 from the selected common metrics artifact. The event Micro-F1 and recall tradeoffs are also reported. Overleaf should be used for an independent recompilation after upload.

## Automated source validation

- Citation keys, cross-reference labels, figure paths, and included LaTeX files: passed.
- TeX build: verified compiled PDF already present; no rebuild performed in this packaging pass.
