# UM-C5 completed L4 run — independent artifact review (2026-12-27)

Source: Drive review archive (private file). Downloaded locally to `results/UM-C5/UM-C5_review.zip` (5,545,387 bytes; SHA-256 `73ca78aad27ef73b8ed4ce192752960820a96faf444b62fb0732b3857300ac19`); CRC verified; 329 entries extracted into `results/UM-C5/final/` without replacing the historical profile artifacts. All 36 principal done records, status 36 done / 0 failed / 0 skipped / 0 pending, 192 comparison rows, 5 figure pairs. Training checkpoints and full prediction arrays are not bundled in the review ZIP; their Drive integrity is not independently verified in this review. No official validation or test evaluation reported.

## Results

- Four-fold mean MAE by horizon (15/30/60/180 minutes): A1 departures 0.7009/0.7140/0.7242/0.7412, arrivals 0.7044/0.7139/0.7229/0.7395; A2 departures 0.7006/0.7128/0.7235/0.7419, arrivals 0.7013/0.7082/0.7169/0.7330; A3 departures 0.7014/0.7150/0.7257/0.7460, arrivals 0.7009/0.7099/0.7181/0.7358 (rounded from log values).
- Four-fold macro-F1: A1 0.8200/0.7510/0.6774/0.5485; A2 0.8169/0.7493/0.6757/0.5480; A3 0.8120/0.7454/0.6739/0.5471.
- Under the report's registered day-block comparison rules, A1 and A3 beat B09 on all 8 flow task/horizon comparisons; A2 passes 7/8. All three pass 8/8 vs B02, B05, B06 for flow. No model passes vs the blend on both co-primary flow metrics (RMSE improves, MAE gain too small or negative). No new model passes against status persistence B02. No registered pairwise superiority among A1/A2/A3.
- Summed job durations: A1 11104.48 s, A2 10828.18 s, A3 7072.20 s. A3 is 36.31% lower than A1 and 34.69% lower than A2 in observed runtime (different selected epoch counts; not an epoch-controlled speed claim). 8.419 h cumulative ledger, about 23 CU at 2.73 CU/h including earlier recorded work; current actual balance unrecorded.

## Qualifications and next decision

Only development F1–F4, seed 0, reduced capacity, four-epoch cap, some jobs still improving at the cap, occasional AMP-overflow skips, and paired day-block inference. Do not equate this with full C2 event/community uncertainty or independent final-test performance. The hypotheses for graph-specific benefit, alternative temporal representations, multi-task transfer and reliability/robustness are not resolved by C5 core training. Next proposal: budget-gated UM-C5G and UM-C5R, then C6 confirmation and C7 final evaluation. Obtain Amine's actual compute-unit balance and approve the schedule before allocating GPU. No GitHub publication performed in this review.
