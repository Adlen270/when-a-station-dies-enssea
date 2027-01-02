# V2.5.1 and V2.5.2: lightweight by default, strict when it matters

Replaces the usage sections of `research-lab-v25.md`, which is kept as history. C0-C3, the owner's checkpoints, the selective critic and the manual ChatGPT/Claude handoff are unchanged.

## 1. Which workflow?

**Ordinary project (default).** `NEXT.md`, `EXPERIMENTS.csv` and evidence files. No queue, no database, no registration. A course assignment, a single model comparison or one batch at a time belongs here.

**Full workflow.** Use the queue only when at least one of these is true, and write which one in `NEXT.md`:
- more approved experiments are waiting than the budget can run, so their order matters;
- two workers could pick the same job;
- runs are long enough that a crash and its cost must be tracked.

The two tools below work without the queue:
- `nested_discover`: use it when a verified baseline exists and the answer would change the next experiment.
- `transfer_candidates`: use it when planning a project similar to an earlier one.

## 2. Queue

Standard library only. Keep the database outside Git. `--root` is the folder that contains the evidence files.

```
python lab_v25.py --db ../lab.sqlite register amine --role owner
python lab_v25.py --db ../lab.sqlite register claude
python lab_v25.py --db ../lab.sqlite register chatgpt
python lab_v25.py --db ../lab.sqlite authorize my-project 3600 --by amine
python lab_v25.py --db ../lab.sqlite add task.json
python lab_v25.py --db ../lab.sqlite claim my-project claude
python lab_v25.py --db ../lab.sqlite finish E-001 claude 120 evidence/E-001.md --gain 0.12 --interval 0.03 0.21
python lab_v25.py --db ../lab.sqlite review E-001 chatgpt promote --note "checked split and interval"
```

The other commands are `status`, `history`, `fail`, `recover`, `retry`, `amend` and `link`. The task format is still `templates/v25_task.json`.

**Experiment and attempt.** An experiment is the question: project, data, split, metric, control, family and parameters. Code revision, wording, cost and threshold are not part of it. An attempt is one execution on one revision. Finished attempts, reviews, budgets, retries and links cannot be changed or deleted through the database.

| Situation | What to do | Rule |
|---|---|---|
| Job failed (memory, disk, Ctrl-C) | `fail` (automatic in `run_batch`), then `retry` | Its cost is kept; after 3 attempts per revision the owner decides |
| Worker died | `recover`, then `retry` | Releases the reservation; charges the cost you give, or the time since the claim |
| Code was wrong | `retry --revision NEW` | Needs approval from someone other than the worker; the old result stays |
| Result is disappointing | nothing | The same revision cannot be rerun |
| Budget is too small | `amend` | Owner only, with a reason; earlier budgets stay visible |

**Comparing revisions.** Results from another code revision count only after `link`: the control is rerun at both revisions and must give the same score on the same data, split and metric, with an evidence file. This shows that the evaluation is unchanged, not that every model family is.

**Verdicts.** The gain is always "higher is better" and matched to the control.
- `promote`: the gain reaches the threshold, the interval is above zero and the registered artifacts exist.
- `negative`: the interval excludes a useful gain. This is evidence.
- `inconclusive`: everything else, including any result without an interval. This is not evidence against the idea.

**Priority.** Expected useful gain per expected second. Reviewed results of the same family on the same contract move the expectation, weighted by their precision. An unsuccessful result (no gain, or an interval that excludes a useful gain) never raises the priority, whatever its cost and whatever came before. The cost of this rule: a family with a bad record recovers only through a result that may be useful, not through milder or on-time failures. Infrastructure failures cost budget but do not change the scientific expectation.

**Track allocation.** Default 60 % optimization, 30 % discovery, 10 % integration. These are ceilings: one track cannot use another's share until the owner amends it. `status` says why a job is blocked.

## 3. Failure discovery

```python
from research_engines.failure_discovery import nested_discover
report = nested_discover(bundle, plan, spec, "rmse", block_length=48)   # block_length in time mode only
report["conclusion"], report["reason"]
```

The conclusion is "reliable failure discovered" or "no reliable failure discovered". The second is a normal result, not an error.

- **Selection bias:** the rule is chosen on inner out-of-fold losses and tested on the untouched outer fold.
- **Null comparison:** for independent rows, the whole search is repeated on permuted losses. For groups and time, signs of independent-unit contributions are flipped.
- **Dependence:** groups are the units in group mode. In time mode, slice and rest are compared inside time blocks, so slow drift is not reported as a failure, and the result must also hold with blocks twice as long. A block cut by a fold boundary counts once, and rules are chosen on rows that end at least one block before the outer fold. Data with groups or time is refused in iid mode.
- **Multiple comparisons:** one test per report, whatever the number of rules searched. Fold p-values are Holm-adjusted. If you run several metrics, models or column sets, give their number as `planned_tests`.
- **Report:** searched and excluded features with the reason, each fold's rule, effect and support, the within-fold effect, its interval and the null.

## 4. Transfer

`transfer_candidates` labels each card `positive`, `negative` or `unresolved`. Every card is a hypothesis to retest locally.

## 5. Benchmarks

```
python -m benchmarks.v251_run stability --output new-file.json     # also: priority, discovery
```

Settings and decision rules are in `benchmarks/v251_protocol.json`; results and their limits are in `evidence/V251-UPGRADE.md`. Existing result files are never overwritten.

V2.5.2 changes and results: `benchmarks/v252_protocol.json` and `evidence/V252-UPGRADE.md`.

## 6. What this does not do

- Names are declared, not authenticated: someone who registers a false name or role is not detected.
- The queue checks that evidence exists and has not changed, not that it is true.
- Seconds are recorded, not enforced. Someone must check that a worker is dead before `recover`.
- V2.5 databases are not migrated; V2.5 was never in production.
- Failure discovery can miss exclusive-or patterns, regions that only vary over periods longer than a block, and rules with more than two features. An effect can be irreducible noise rather than a fixable error.
- In group mode, folds share training data, so its test is approximate; its error rate is measured in the benchmark.
- It has not been shown that any of this improves research results.
