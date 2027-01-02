# UM-C4.5 independent review (2026-12-26)

Source: Colab review archive (private file), Drive folder (private file). Report and three E tables recovered directly from Drive. The complete ZIP remains on Drive; local download failed due to DNS. No protected official validation/test outcomes were loaded in this run according to the report.

## Verified report findings

- Code UM-C45-conditional-v2; 52/52 preflight checks, 92/132 prediction coverage. B/C/D/E done; A skipped_budget (364.9 min planned vs 53.9 min remaining). 1579 seconds, 1.197 estimated CU; actual end balance not recorded.
- B: no global comparison passed (0/60); maximum minimum subgroup MAE gain against matched controls 0.9%, below 5% requirement. Gating median gain 0.01%. Graph learning remains an optional controlled challenger, not demonstrated useful by this linear probe.
- C: average relative MAE q,p -0.18%; unweighted q,p -0.52%; q,N +0.45%, no accepted structured representation. Use separate nonnegative arrival/departure heads as control.
- D: 0/4 horizons meet all requirements for each status predictor. Do not mandate transition head.
- E: flow_shared is parameter matched (100,710 vs 100,884 independent). NLL improvement vs independent, seeds 0/1: D 1.08%/1.68%, A 1.47%/6.02%, status CE 3.28%/3.78%. However, arrival MAE worsens in seed 0 (0.76245 vs 0.75740), and status macro-F1 drops in both seeds (0.70460 vs 0.70943; 0.69966 vs 0.70458). Thus evidence supports testing selective sharing, NOT declaring it superior on registered metrics. Two seeds, 300 steps, F1 inner holdout only. Gradient conflict is not proof of negative transfer.
- Prior C4 report: chronological horizon-specific blend +2.52% vs B09; regime gating retrospective, incremental gain over calendar ~0.14 pp. C45-A not evaluated.

## Recommendation

Do not run the unchanged A on its projected >6 h schedule. If necessary, pre-register a smaller budgeted chronological probe with stratified past-fold training cells and fixed controls, then start C5 controlled selective sharing with seasonal fusion and independent forecast heads; compare with independent and fully shared encoders under matched protocol. Graph and regime branches remain hypotheses. Preserve the official validation and test. The 40 unavailable prediction rows must not be silently treated as completed results.
