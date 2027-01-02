# UM-C5 independent L4 profiling review (2026-12-26)

Source: Drive MyDrive/UM-C5/UM-C5_review.zip (file ID (private id)).
Local original: results/UM-C5/UM-C5_profile_review.zip, 185567 bytes, SHA-256 50d27590487f6810e7e6b0f5c8c9f00c18c266f8370d9559f59c37865d07c3b8. All 19 archive entries extracted after path/CRC checks.
Package matches approved v2 SHA-256 bbd0b47ac6b1d7afbeb79ce63039c88098d47b4211ce7a58aba9fa859c33dc5a; C5 hash f47828f491391f3e.

## Observations
- NVIDIA L4, all 1200 stations, development rows only [0,29184).
- 22 cache outputs match C0; 14/14 contract, 192 boundary rows and 23/23 C5 checks passed.
- 18/18 profile units successful (9 per capacity), effective batch and microbatch 16; all measured losses and predictions finite, no skipped AMP steps. FP32 gradient accumulation tolerance passed; 12 timed training steps per unit, not a complete epoch.
- Profile itself 69.6 s; setup 91.9 s; run log 15:24:00 to 15:26:03 UTC. Ledger 0.028 GPU-h excludes setup and boundary/report time, so not an actual billing reading. CU before/after unrecorded.
- Standard A1 peak reserved 20.53 GiB, reduced A1 12.15 GiB. Reduced A2 5.05 and A3 4.63 GiB.
- No principal training jobs completed; no predictive rankings or official validation/test scores.

## Cost decision (not yet approved)
8-epoch schedule (inner selection and refit; 25% safety margin): standard 26.48 h, reduced 21.50 h. Typical 5+4 estimates 12.11 h and 9.87 h respectively without margin; neither guarantees budget fit.
Recalculation using saved per-job raw upper times and per-origin prediction overhead (OOF shape recovers origin count): reduced 4+4 upper 11.05 h (A1 4.22, A2 4.37, A3 2.46); reduced 5+5 upper 13.66 h; standard 3+3 upper 10.31 h and 4+4 upper 13.54 h. Estimates include 25% margin but not setup/report; 12 h cap = 32.76 CU at 2.73 CU/h.
Recommend reduced capacity, uniform max 4 inner epochs and refit to best epoch, all 36 jobs/F1-F4/seed0, subject to Amine approving and confirming current CU balance. A 4-epoch cap may truncate learning; disclose cap-hit and compare learning curves; no automatic extension or selection on outer outcomes. Recalculate estimates and bind budget/checkpoint gate to exact approved configuration without rerunning unchanged timing. A1 reduced is safer on memory. No reduction in stations/folds/tasks. No new training authorized yet.
Before full training, close outstanding implementation review conditions: source/target/mask/ordered key equality for baseline comparisons; exact approved configuration/profile and whole-schedule resource gate; uncertainty sensitivities and corruption limitations explicitly scoped. Preserve profile compatibility only for changes that do not alter training performance; otherwise reprofile changed units.
