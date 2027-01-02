# V2.4.1 CPU reference research engines

Reusable Python reference implementations for numeric tabular data and causally prepared tabular time-series features. This reference layer supplements V1.1; it does not replace project-specific neural or multi-output architectures. CPU-first, with explicit contracts and no remote execution, network calls, or external submissions.

## Install, verify and replay

From the repository root:

    python -m pip install -r requirements-engines.txt
    python -m unittest discover -s tests
    python lab.py check --strict
    python -m benchmarks.run_engine_replay

Optional dependency ranges are compatibility targets, not tested version matrices. The saved replay uses versions listed in evidence/V24-ENGINES.md.

## Contract example

    from research_engines import Bundle, make_plan, audit, portfolio
    bundle = Bundle(X, y, row_ids, feature_names)
    plan = make_plan(bundle, mode="iid", n_splits=5, confirmation=sealed_indices)
    report = audit(bundle, independently_constructed_eligible_ids, plan)
    assert report["pass"]
    results = portfolio(bundle, plan, "rmse")  # developmental results only

For grouped tasks, provide groups and mode="group". For time tasks, supply numeric origin and label availability in the same units, mode="time", and document any removed immature-label/embargo rows. Chronological validation uses expanding training and same-time panel units; separate implementation needed for combined group/chronological constraints, fixed-length rolling histories, repeated evaluation, neural sequence or multi-horizon outputs. Audit expected population independently from the feature pipeline. NaN features permitted; labels must be genuine and finite. All baseline preprocessing is fit on fold training only. Do not use global feature selection, target encoding or future-aware preprocessing before constructing the bundle. Data fingerprint covers actual values; split fingerprint covers fold identity and configuration. Predictions carry row IDs, split ID, candidate and runtime.

| Skill/engine | Available reference implementation |
| --- | --- |
| Data forensics / evaluation | Bundle, audit, SplitPlan (iid/group/time), MAE, RMSE, binary AUC/logloss |
| Baseline / model optimization | Fixed-count portfolio: dummy, ridge/logistic, ExtraTrees, histogram GBDT; explicit ModelSpec parameters |
| Signal discovery | Incremental family ablation on frozen development folds, BH/BY for supplied valid p-values |
| Error decomposition | Metric-aware supplied Boolean slices, minimum support |
| Residual intelligence | Regression correction on inner OOF residuals with untouched outer development folds |
| Representation | Causal grouped row lags with optional exact time-step check |
| Opportunity & synthesis | Explicit plausible-gain/evidence/cost ranking; interventions remain project-specific |
| Prediction integration | Two-model nested OOF-selected convex weights; outer development score |
| Verification | Paired IID/group/moving-time-block bootstrap with explicitly chosen units, frozen single-model confirmation |
| Research Director | Checkpoint/stagnation/budget recommendations; owner approvals and actual ledgers remain external |
| Research memory | Explicit authorized aggregate JSONL cards, duplicate-ID protection and tag/text retrieval, single writer |

## Operational limits

- Numeric tabular representation, not automated domain discovery, categorical encoding or arbitrary sequence architectures. No GPU-specific training or automatic external submissions.
- Development selection remains exploratory. Nested correction/blending evaluate development folds; only single-model refit/frozen evaluation adapter is implemented for final confirmation. Project-specific final correction/ensemble refit must be tested separately.
- A frozen hash and approval flag are not a tamperproof seal. Keep labels separately controlled when possible; record exact confirmation access with the budget ledger; no automatic enforcement beyond recorded values. Paired intervals assume user-justified dependence/resampling; BH/BY requires valid preregistered p-values; no FDR guarantee from ablation alone.
- Portfolio count is a soft resource bound, not equal GPU hours or hard timeout. Run authorized jobs through existing executor if limits are necessary. Model families may fail on rare-class folds; errors explicit, not discarded.
- Memory retrieval is lexical, not a learned meta-policy; record negative findings and limitations, review files for confidentiality. No API-powered ChatGPT–Claude automation; keep manual batch handoffs. Director outputs recommendation, not permission.
- Synthetic replay compares ridge alpha grid to diverse portfolio at same candidate count (different compute). NOT a replay of the two agent workflows, not blinded, no proof of competitive superiority or calibrated FDR. Separate frozen equal-compute evaluation on unseen real problems required.

## Start a new project

Use research-director, register objective and budget, select correct task adapter. Air Pollution Forecasting C0: pilots/air_pollution/README.md. Obtain actual CSV, run structural preflight, verify eligible windows and use the assignment's required recurrent architectures.
