# Research Lab V2.4 — unseen-problem protocol

**Status:** integrated workflow; V1.1 remains the validated execution layer. New specialist skills are operational agent instructions; V2.4.1 adds reusable CPU reference engines documented in [research-engines.md](research-engines.md). Not all domain-specific or statistical procedures are automated. Do not claim benchmarks or competition wins until measured. The aim is the best reliable score per time/compute, not running all skills on every project.

## Start a competition or research project

Amine provides the official problem and rules, authorized dataset reference, objective, deadline, allowed execution environment and budget. Read STATE.md, NEXT.md, VALIDATION.md and AGENTS.md. Start with `research-director`. Skills in `.claude/skills/<name>/SKILL.md` are shared and may be read by either agent; Claude Code can invoke them as project skills. Do not load every skill for each task.

Select a profile:
- competition-tabular: classification/regression/ranking, data grain/joins, metric, group/stratified/temporal splits as appropriate, legal external data and exact submission format.
- competition-ts: forecasting or sequence tasks; forecast origin, availability/reporting lags, entity/horizon, rolling or grouped chronological folds, purge/embargo based on overlap, block/group uncertainty and resampling. If V1 evaluator cannot handle the design, use a separately tested project evaluator; never silently substitute IID validation.
- banking: authorized local execution only; schema/synthetic or explicitly authorized non-sensitive aggregate information for AI; no raw / row-level data, secrets or sensitive outputs in Git, Kaggle or outside the bank. Out-of-time evaluation, benchmark métier, stability, calibration as relevant, operational limitations and review. No public submission. Owner/bank approval required for transfers or deployment.

## Stage and checkpoint schedule

| Stage | Skills | Required decision/artifact |
| --- | --- | --- |
| 0 Foundations (C0) | problem-data-forensics, evaluation-design | Verify independent eligible training/eval/test populations, full coverage, exact metric, prediction-time semantics, rules, split plan and confirmation access budget. Block invalid work. |
| 1 Strong start (C1) | baseline-portfolio | Trivial + strong diverse models; aligned full-coverage OOF/test artifacts, resource costs. Aim baseline by 15% budget; adjust if infeasible. |
| 2 Explore + exploit | signal-discovery, problem-decomposition, residual-intelligence; representation-engineering, model-optimization | Two complementary tracks. Fast bounded pilots; preserve reusable components even when candidate loses. |
| 3 Synthesize and allocate (C2) | opportunity-assessment, solution-synthesis, model-optimization | Rank high-impact plausible gains vs cost; allocate; turn discoveries into interventions or documented kills. Rotate family on stagnation. Iterate stages 2–3 within budget. |
| 4 Integration | prediction-integration | Diverse OOF blend, permitted postprocessing, nested learn/selection, inference validity and final shortlist. |
| 5 Confirm and deliver (C3) | research-verification | Frozen candidates, independent audit, reserved confirmation and owner-approved output/submission. Track feedback budget. |
| 6 Reuse | research-director | Final evidence, reusable feature/model registry, negative results, updated assumptions and next step. |

Amine approves C0, material budget/scope changes at C1/C2, and final external submission/transfer. Within a checkpoint's approved fixed budget, agents may choose routine experiments and pivot to different allowed families without asking after every run. ChatGPT and Claude Code still need manual triggering and authorized execution; no paid API, auto-launcher or submission is introduced. Keep one active **batch** in NEXT.md, with independent bounded work items. No agent claims to have run another agent or compute without evidence.

## Operating rules

- Aggressive exploration, strict confirmation. Reserve a genuinely untouched confirmation partition or justify an alternative; discoveries and model/weight selection use development folds only. A sealed set is not a tuning set. Default at most 3 confirmation rounds including one final reserved round; define per-project public submission quota separately (suggest <= 1 milestone submission per C1/C2/C3 and respect actual competition limit). Public feedback never overrides the preregistered selection rule. Count accesses even if candidate loses; do not silently reset the quota. If insufficient holdout data, use justified nested evaluation, not invented reliability.
- Initial search allocation after foundations: 60% direct optimization, 30% structural exploration, 10% integration/reserve. Defaults, not scientifically proven optimal. Record hours, elapsed budget, and access count. Maintain a discovery floor of 10% until exhaustion review. Before spending, estimate then record actual cost; checkpoint/stop work if budget cannot cover. Kaggle is preferred for permitted competition compute; verify real limits, packages, internet restrictions, data path, checkpointing and environment. No automatic external transfer.
- Stagnation default: 5 comparable pilots or 20% of remaining search budget without a stable practical gain (minimum specified per project from metric/noise/cost). Revisit fundamentals and choose orthogonal strategy rather than repeat parameter tuning. No declaration of problem saturation without at least three genuinely distinct families, headroom evidence with limitations and independent assumption review. Kill a particular path freely with evidence.
- Validation: one versioned split contract, all comparisons matched by prediction unit, fold, target/horizon; fold fitting including preprocessing, feature selection and stacking. Use domain-appropriate dependence-aware inference and explicit multiple-testing handling for claimed discoveries. Samples are smoke tests unless formally justified. Unusual gains trigger an immediate coverage/leakage audit. Keep the original champion until evidence supports promotion.
- Efficiency: cache transformations by data/split/code/parameters, profile before tuning, use multi-fidelity pilots only where fidelity predicts full-data performance, promote on full eligible training. Multiple track outputs can run in parallel only on authorized resources; avoid redundant experiments through shared registry. Avoid lengthy audits without decision impact.
- A finding is useful if it leads to a tested intervention, reusable component, or evidence-based kill. Avoid equating diagnostic significance with performance. Store model/feature artifacts and OOF/test prediction references (not restricted data) so components can be reused across experiments. No existing solution is required: seek lawful analogous tasks/papers, verify methods on our data; do not depend on target challenge solutions.

## Shared protocol and existing execution

Keep V1.1 `audit_data.py`, `evaluate.py`, `run_lab.py`, `lab.py`, `handoff.py`, and selective research critic. The skills route into supported execution tools; specialized training remains project-specific, and unsupported split/prediction designs require tested code. Existing `EXPERIMENTS.csv`, `HYPOTHESES.md`, `evidence/`, `results/` and handoffs remain the source of evidence. Use a project namespace in artifact references; do not overwrite another project's records.

Start from templates/research_profile.json, templates/opportunity_card.json, templates/model_card.json and templates/assumption_card.json. Store project manifests and records in an authorized path. Each hypothesis/opportunity records claim/mechanism, prior evidence, owner, direction, practical threshold, proposed intervention, expected cost, result, interval, decision and related artifact IDs. Record pre-test version/hash; a filled card alone does not prove preregistration. Prediction artifacts need explicit keys and hashes; never use row position as identity. Track environment package versions and executor in each manifest, including actual eligible training/eval counts and time. Store feature transformation code/config and inference compatibility.

`research_v24.py` is a small structural guard: compare two CSV key sets or check a checkpoint budget ledger. It cannot enforce access to hidden labels, validate statistical inference or stop a remote GPU job. Use project-specific split/manifest verification and actual executor limits.

## Skill map

| Skill | Role | Reuse / intended execution |
| --- | --- | --- |
| research-director | checkpoints, portfolio, assumptions, budget | V1 lab/handoff + budget check |
| problem-data-forensics | coverage, source lineage, prediction availability | audit_data.py, leakage-adversary |
| evaluation-design | metric, frozen split, paired comparison | evaluate.py, tabular-adversarial-validation, forecast-backtesting |
| baseline-portfolio | strong diverse models + prediction registry | kaggle-modeling, nvidia-kaggle-skill, zero-shot-forecasting |
| signal-discovery | conditional signals, interactions, null controls | custom fold-safe pilots, SHAP only when useful |
| problem-decomposition | error slices and regimes | time-series-segmentation, custom slice pilots |
| residual-intelligence | OOF residual signal and correction | nested project learner |
| opportunity-assessment | achievable intervention headroom, kills | learning curves, matched oracle pilots |
| representation-engineering | feature factory and reuse | experiment-pipeline, custom transforms |
| solution-synthesis | mechanism-to-model, literature transfer | experiment-design, project-specific model |
| model-optimization | budgeted search and efficiency | run_lab.py, NVIDIA skill, profiling |
| prediction-integration | OOF blend / stacking, postprocessing | key guard, nested meta learner, evaluate.py |
| research-verification | independent challenge and held-out confirmation | evaluation-reality-check, research critic, evaluate.py |

## Build and verify by waves

Do not delay actual projects to build all possible engines. Wave 1 run the protocol and V1 bridge on public planted/null data and a genuinely new allowed competition (C0 + C1); Wave 2 test discovery and residual/decomposition with controlled planted/null cases; Wave 3 verify synthesis, integration and independent confirmation; add reusable engines only for repeated bottlenecks. All 13 skill descriptions include acceptance scenarios, not executed acceptance results. Freeze synthetic seeds, difficulty, pass metrics and replay holdouts before measuring; include null, group/TS dependence, wrong coverage, leakage and artifact alignment. Compare V2.4 versus V1.1 at equal budgets with same legal data, splits/metrics, independently held-out scores, runtime, false discoveries and transfer. No retrospective cherry-picking of cases or leaderboard feedback. Before claiming better performance, test on multiple unseen problems and report uncertainty. This upgrade's structure/tests do not establish independent behavioral or model-performance validity.

### Budget ledger example
Set all resource caps and project fields before running. An entry in templates/budget_ledger.json's entries array records actual usage for a batch or consultation: `{"id":"E-001","checkpoint":"C1","gpu_hours":0.5,"cpu_hours":1,"elapsed_hours":0.5,"confirmation_rounds":0,"public_submissions":0}`. Record each consultation independently (increment one per access) and avoid double-counting overlapping elapsed time. Compare actual limits with executor records; the checker only checks what was logged. See evidence/V24-WORKFLOW.md for structural verification.
