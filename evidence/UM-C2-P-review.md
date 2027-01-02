# UM-C2-P independent review — 2026-12-24

## Evidence preservation
- Corrected Drive archive retrieved in full and CRC validated: `results/UM-C2/UM-C2_review_corrected.zip` (2,888,708 bytes, 57 entries; SHA-256 `20e6dfcb24a37e47038756aab836ab9aa485b31e9152d96718ac1159ca299c06`).
- Extracted to `results/UM-C2/archive_corrected/`. Original failed-P archive and original extracted results retained. All 23 A/B/D/E archive entries are byte-identical, all four status entries unchanged. Corrected code and c2_12_profile_memory_throughput PNG/PDF included. Source Drive archive: private Drive file.
- NVIDIA L4, 22.0343 GiB, 1,200 stations, 36/36 successful configuration/microbatch rows, zero OOM/errors; seven configurations, 23.1 s recorded profiling runtime (excludes other session time). No real loss, no model selected, no test scores. No independent GPU rerun; reviewed raw CSV, JSON and source.

## Results
| Proxy | Lookback | Best microbatch | Train ms/origin | Peak allocated GiB | Estimated F4 epoch min |
|---|---:|---:|---:|---:|---:|
| GRU temporal 3 heads | 96 | 16 | 4.46 | 7.42 | 1.90 |
| GRU temporal 1 head | 96 | 8 | 4.50 | 4.33 | 1.92 |
| GRU single graph | 96 | 16 | 4.47 | 7.42 | 1.90 |
| GRU two graphs | 96 | 8 | 4.72 | 4.33 | 2.01 |
| GRU temporal 3 heads | 192 | 8 | 8.67 | 7.41 | 3.69 |
| Patch-16 GRU | 672 | 2 | 5.69 | 1.71 | 2.42 |
| Patch-16 GRU two graphs | 672 | 4 | 6.05 | 2.18 | 2.58 |

The train times include window materialization and synthetic forward/backward/optimizer steps. Per-origin includes the whole 1,200-station network. Peak reserved GPU memory differed from allocated (e.g., GRU 96 temporal mb16 11.19 GiB reserved vs 7.42 allocated). One day, 2 days, and 7 days at 15-minute intervals. Patches of 16 steps reduce recurrent sequence to 42 tokens, but these timings do not measure accuracy or prove a superior architecture. The reported best settings all keep effective batch 16; the two tested mb32 patch settings actually use effective batch 32, as confirmed by CSV and code. Consequently, they are excluded as matched-batch evidence, and should not be chosen without deliberately changing the batch contract.

## Cost planning
| Stage | 8 epochs full | 15 epochs full | 8 epochs 1/8 origins |
|---|---:|---:|---:|
| C3 | 5.1062 h | 9.5741 h | 0.6383 h |
| C4 | 0.0151 h | 0.0151 h | 0.0151 h |
| C5 | 28.9957 h | 54.3669 h | 3.6245 h |
| C6 | 12.1674 h | 22.6527 h | 1.6821 h |
| Total | 46.2844 h | 86.6089 h | 5.9599 h |

Not a guaranteed upper bound: 15 epochs is merely the longer scenario for these lightweight 15–44k-parameter stand-ins, synthetic loss, two measured optimizer cycles after warmup, with 15% overhead. Actual models, validation, checkpointing, CPU/analysis and Colab idle time may cost more. C4 estimate is residual inference only, not full diagnosis. No CU rate or balance supplied (null fields), so no actual CU calculation or budget approval. Compute units = hours x observed CU/h. C5 is ~63% of typical projected GPU time. Reduce architecture multiplicity and promoted configs before reducing scientific evaluation coverage. Reserve time for one final frozen test protocol and diagnostics. The 1/8 scenario is not a comparable eight-epoch training budget: ~one full-data pass in aggregate at eight epochs, coverage depends on sampler. If used for preliminary screening, require deterministic disjoint/stratified origin blocks, equal exposure for matched configurations, all 1,200 stations, full evaluation populations and full-data retraining of promoted models. No sampling decision adopted.

## Decision
Accept the corrected profile as a successful feasibility measurement; C2's five execution checks are complete. Maintain previously registered scientific conditions for C3 (see `evidence/UM-C2-review.md`): validated station-specific input availability extension; fold/inner-local learned preprocessing/OD; locked test; keyed full evaluation coverage and paired rules; actual 1-epoch full-origin real-loss timing/checkpoint/evaluation pilot, documented balance and current CU rate. Recommend beginning with statistical / persistence / historical references and simple matched per-station DL baselines, not running the entire estimated 46-hour grid blindly. No full C3 training authorized by this review alone.
