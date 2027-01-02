# Independent research and submission audit — 26 December 2026

Scope: actual repository and PC evidence through the completed C3B diagnostic archive; C4 package 2 in progress according to the last observed run, not certified complete. This is a development audit, not final acceptance.

## Professor's repository requirements

| Item | Status | Evidence / remaining work |
|---|---|---|
| README.md | Partial | Problem, results, figure links and two-command data audit; final <=3 commands for installing, obtaining data/model and running the app, verified clean-machine, pending. |
| requirements.txt | Partial | Present. Validate versions/install on clean environment, include final app and training dependencies (including GPU/XGBoost if needed). |
| data/ | Partial | Archive audit and acquisition provenance exist; add lawful retrieval/rebuild route, source/licence documentation, and small reproducible sample. Never commit raw large files. |
| src/ | Strong, ongoing | Reusable audit/data/contract/validation/baseline/STGNN/diagnostic code; final architecture and inference still pending. |
| notebooks/ | Partial | C1/C2/C3/C3B/C4 orchestration and some executed notebooks; keep exploration/figures and thin entry points, no duplicated core code. |
| experiments/ | Strong, ongoing | Configs and research logs; final frozen configs, seeds and run manifests pending. Actual evidence also in results/. |
| app/ | Not implemented | README only. Build functional inference app with station/horizon selection, arrivals/departures/status, visible predictions, calibrated uncertainty if validated, new-input tests, screens and user guide. |
| report/ | Partial | Outline and figures available, not a finished report. |
| DATASHEET.md | Partial | Data coverage, target/mask, reconstruction and limitations exist. Complete actual source URLs, licences and portable preprocessing/retrieval instructions. |
| MODEL_CARD.md | Partial | Development card and baseline results exist. Final trained model card, held-out performance and operational limits pending. |

## Report sections (5.2)

1. Abstract — pending final findings.
2. Introduction — project question already defined; write contributions accurately.
3. Related work — synthesize 5–10 verified papers, >=3 from 2020 onward; cite adaptations of STGCN/Graph WaveNet/AGCRN and relevant reliability/multi-task work.
4. Data — C0 evidence strong; source licences, selection reconstruction caveat and feature real-time assumptions must appear.
5. Methods — contract, losses, baseline configs and graph implementations exist; final architecture, equations, optimization and course links pending.
6. Experimental protocol — C2 protocol strong; write actual execution schedules, compute, seeds, masks and deviations, not only planned schedule.
7. Results — C1/C2/C3/C3B plots and tables exist; completed C4, final comparisons, matched ablations, robustness, error analysis and uncertainty remain.
8. Application — not yet implemented or demonstrated.
9. Discussion — document negative results, limits, observational rather than causal outages, ethics, cost and future work.
10. Conclusion, references, AI/external resources statement and contribution table — pending; distinguish human work, ChatGPT and Claude assistance and actual team contributions.

## Scientific assessment

- Strong: independent raw reconstruction (24,307,206 train OD trips, zero mismatching cells), 22 verified cached outputs; 1,200 nodes; explicit task/horizon masks and train-only graph/normalizer; four expanding purged development folds; adversarial checks; keyed OOF and saved negative results; production of figures and reproducibility records. 
- Baseline screening: seven completed configurations (B01–B06, B09), 84 jobs over four folds and three tasks, seed 0. B07/B08 incomplete; B10/B11/B12/B12N deferred. Do not claim 13 complete baselines. Strong naive methods remain relevant at long horizons/status.
- C3B: all six graph jobs and two controls complete, F1 only; epoch selection mismatch (GRU 5 vs graph max 3), capacity differences (STGCN ~37.5x GRU), single seed, five graph fits still improving at cap. STGCN departures ~1.90% MAE improvement against no-refit GRU is a lead, not proof of superiority/spatial causation. AGCRN underperformed in this schedule. No claim about generalization to unseen outages or official test yet.
- C4: retrospective analyses generate hypotheses only; exploratory uncertainty is not C2 confirmatory inference. Chronological tests required before adoption.
- Fundamental gaps: only selected active/core stations, reconstructed selection script absent, outcome-conditioned outage tier sparse; status labels stale/change-only, re-identification deferred, weather excluded and real-time trip availability assumed. C0 inspected test characteristics descriptively; model tuning/training/scoring must not use test outcomes. No claim of completely unseen test distribution.
- Final confirmation: preregister a small evidence-driven candidate set; matched temporal/graph/parameter/epoch controls, task-sharing and regime ablations only where C4 supports them. Evaluate paired common cells, horizon/direction, rare status transitions, input-visible disruptions, missing-data robustness, station communities/events and block uncertainty. Preserve 6-contender official-validation cap, 3/4 direction consistency, 1% gain and Holm-adjusted inference per C2. Use frozen final test once; no retuning. Record actual budget and seed sensitivity.

**Verdict:** strong research and engineering foundation for a course project; not a completed final project. Highest priorities: C4 review, constrained C5/C6 confirmation, functional app, final report and clean-environment reproduction. Do not expend the remaining GPU budget on unrelated baseline expansion or infrastructure.

## C4 completion update (26 December)

C4 complete, original archive verified; 39 exploratory entries, 22 figures. Review at results/UM-C4/INDEPENDENT_REVIEW.md. Scientific confirmation, final model, app, clean-machine execution and final report remain pending.
