# UM-POST preparation (2026-12-27) — post-test supplementary analysis, NOT executed

Prepared by Claude for ChatGPT's review and Amine's approval. No GPU was launched; nothing was trained, tuned or evaluated on
official validation/test data; no Drive access; no push. Protocol: `tasks/UM-POST.md`.

## Deliverables
- Package `outputs/UM-POST_upload/UM-POST_package.zip` (SHA-256 `cd671ea173cdec15a5ef82d8f3442f6ab83b538276eb27fe81b56daeaee8ad57`,
  5.64 MB, 189 files + cache reference files) and notebook `outputs/UM-POST_upload/UM-POST_Supplementary.ipynb`
  (SHA-256 `a975f98e21aedde508bb047b1f931305d9e4a2ece751a920cf69bf5e4ae384d8`; embeds and enforces the package hash).
  Built by `experiments/UM-POST/build_package.py`, which asserts the frozen code hashes.
- Wrappers `src/post/` (config, budget, guard, runners, q_ablation, compare, report, package, driver); pinned reference
  statistics `experiments/UM-POST/reference/` (38 files, SHA-256 manifest); CPU scripts POST-07 / POST-08 (not run);
  tests `tests/test_post.py`.

## Findings that shaped the design (verified)
- `A3-direct` (anchor → learned intercept; seasonal features incl. the profile input and station embedding kept) and the q
  switch (`RASPNet.att`) already exist in the frozen C5 code as prepared, never-launched controls; no C5/C6 run used them.
  `c6_seed_variation.csv` is empty: no A3 seed-1 run exists. No duplication.
- Historical job keys reproduce exactly from the frozen code: A3 s0 `96f7b21cdc9eb5d2`, B09 s0 `b8a8b4bc0723bf22`,
  B13 geo `730d4ff75a5baf59` → the POST jobs run the original protocols; only the declared factor changes (A3-direct differs
  from A3 in `anchor` only).
- POST-01 scenarios are the existing C6 `network_gap_1h` (q = 0.75) and `contiguous_gap_6h` (q = 0); both arms come from one
  input batch; the normal arm must reproduce the recorded C6 metrics (relative ≤ 1e-3).
- POST-05 support: L~ = −I (scaled Laplacian of the self-loop-only graph; the frozen builder rejects A = I). Parameter count
  1,247,940 = B13, identical tensors, K = 3, three NodeLayerNorms; the spatial layer becomes the per-station mixing W0 − W1 + W2
  (verified exactly).
- The usual campaign cache setup (`src/research/setup.prepare`) writes to Drive; the notebook instead copies `c1_cache` from
  Drive to `/content/cache` (read) and verifies it with the read-only `verify`.

## Cost model (measured L4 runtimes, 2.73 CU/h; upper = worst-case epochs × 1.25)

| ID | expected | upper | basis |
|---|---|---|---|
| POST-01 | 0.23 h / 0.64 CU | 0.28 h / 0.77 CU | C6 robust unit 40 s per 6 scenarios × 8 task-folds × 2 arms × 1.5 + checks |
| POST-02 | 0.67 h / 1.82 CU | 0.85 h / 2.32 CU | C5 A3 departures F1–F4 2,288 s (cap 4 + 4 epochs) |
| POST-03 | 0.67 h / 1.82 CU | 0.85 h / 2.32 CU | same |
| POST-04 | 0.95 h / 2.59 CU | 1.36 h / 3.71 CU | C3 B09 departures F1 1,143 s + F4 2,156 s (cap 8 + 8) |
| POST-05 | 0.68 h / 1.85 CU | 0.84 h / 2.30 CU | C3B B13 departures F1 2,207 s (3 epochs) |
| POST-06 | 1.01 h / 2.74 CU | 1.25 h / 3.41 CU | B13 F1 training × 1.52 (F4/F1 epoch ratio) + eval + B09NR F4 |

Session setup ≈ 0.25 h (0.68 CU) and report reserve 0.1 h (0.27 CU). POST-01–05: expected ≈ 9.7 CU in total; on upper
estimates ≈ 12.4–12.6 CU, so the plan does **not** fit on upper estimates even after POST-06 is dropped. Each experiment is
therefore gated when it starts: POST-05 starts only if the actual spend before it is ≤ 12 − 2.30 − 0.27 = 9.43 CU (expected
≈ 7.8); POST-06 would need ≤ 8.32 CU after POST-05 (expected ≈ 9.6), so it is expected to be omitted. The effective cap is
min(12, balance − 3): a balance below 15 CU lowers it.

## Verification (CPU, this PC)
- `tests/test_post.py`: **14 passed, 0 failed, 0 skipped** (23.7 s) from the clean extracted package; also 14/14 in the project.
  Covers: frozen code / reference / key parity; real A3 config + strict-load + SHA refusal; q intervention (equal at q = 1,
  different at q < 1); diagonal support (parameters, K, NodeLayerNorm, exact W0 − W1 + W2 equivalence, why the frozen builder
  is not used); budget plan / gates / in-training stop / 3-CU protection / multi-session accounting with measured balance;
  wrapper hooks route the frozen checks through the ledger; guard (Drive / outside paths refused, `/proc/mounts` ro detection,
  tree diff); archives (results / checkpoints / predictions separation), resume snapshot and restore; comparisons reproduce
  the recorded A3-vs-B09 development gains (2.09–2.72%) and label 1–2-fold results descriptive; real 16-station subset:
  driver preflight end to end (boundary checks, C5 checks 20/20, F4 boundary [0, 26208) / 29184, q check, report, archives) with
  a simulated Drive byte-identical afterwards, a full POST-01 unit (both arms, 3 scenarios, resumable by key, exact F4 target
  boundary); run-mode gates (approval, balance, L4, read-only Drive); POST-07 status targets equal the frozen `targets()` and a
  planted rule is recovered, test application refused without approval; POST-08 daylight-saving lags (EST/EDT and the
  nonexistent hour), causality and fallback.
- Frozen code hashes unchanged: C3 `28ed78a8cd35b7d2`, C3B `61b29299a4ca0988`, C4 `36ce623c685b2b22`, C4.5 `9f88be5886900412`,
  C4.6 `ed4ca33f5b8cd7a5`, C4.7 `fb0604a0d6c0ef84`, C5 `6316f82526e35134`.

## Not verified here (honest limits)
- Nothing ran on an L4 or on the full 1,200-station data: real-checkpoint inference on full data, the C3 key identity against
  the real C3 targets, the data-hash / key parity with the real cache, the C6 parity of POST-01, the micro-batch seeding and
  the training jobs themselves are first exercised by MODE="preflight" / "run" in Colab.
- Whether Colab reports `ro` in `/proc/mounts` for a `readonly=True` Drive mount is not verified; the notebook accepts its own
  successful `readonly=True` mount as the alternative and refuses an existing read-write mount.
- Resume snapshots are downloaded through the browser during training; a blocked download does not stop training but then
  only the in-runtime copy exists.
- POST-07 / POST-08 were only unit-tested (synthetic data and the subset); they were not run on real validation/test data.
