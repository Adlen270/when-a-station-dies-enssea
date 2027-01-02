# Urban Mobility Autopilot — mandatory project requirements

These requirements apply to every development and research stage of the ENSSEA Introduction to Deep Learning final project. They record the professor's sections 5.2–5.4 supplied by Amine on 22 December 2026. Preserve them when moving the project into its Git repository or another execution environment.

## Final report (5.2)

The report must contain these ten sections in order:

1. Abstract.
2. Introduction: context, problem, contributions, outline.
3. Related work: 5–10 relevant papers discussed in the team's own words, at least three published in 2020 or later.
4. Data: sources, size, preprocessing, chronological splits, statistics, biases, and data sheet.
5. Methods: models, losses, training, justification of choices, useful equations, and links to the course.
6. Experimental protocol: baselines, metrics, hyperparameters, seeds, and compute.
7. Results: main comparison, ablations, robustness, and error analysis, with readable figures and tables.
8. Application: architecture, user guide, screenshots, and limits.
9. Discussion: what worked, what did not, why, ethical aspects, limitations, and future work.
10. Conclusion, references, AI and external-resources statement, and contribution table stating who did what.

## Repository (5.3)

Maintain the following required structure in the project repository:

```text
project-name/
  README.md          # Problem, results summary, how to run in at most three commands
  requirements.txt   # Or environment.yml / renv.lock
  data/              # Small samples or download script; no huge raw files
  src/               # Reusable data, model, training, and evaluation code
  notebooks/         # Exploration and figures only
  experiments/       # Configurations, logs, and result tables
  app/               # Functional application
  report/            # Report sources
  DATASHEET.md        # Data description
  MODEL_CARD.md      # Intended use, performance, and limits
```

- Code must run from a clean machine using the README instructions; verify this before submission.
- Fix random seeds and save each run's configuration.
- Provide trained weights or a script that reproduces them in reasonable time.
- Maintain the project's research record and actual experimental evidence. Never fabricate metrics, figures, citations, or successful runs.

## Application (5.4)

- Demonstrate the trained model on new input with a clear input mechanism and visible prediction.
- Include measured confidence or uncertainty when relevant and honestly communicate model limits.
- For P2, an interactive forecast map is a suitable implementation. Support station selection and forecast horizons with model-generated arrival, departure, and station-status predictions as applicable to the final validated task definitions.
- Test the app with new inputs and include screenshots, its architecture, user guide, and limits in the report.

## P2 scientific requirements

Maintain chronological splits and training-only preprocessing. Compare statistical and per-sensor deep baselines with a spatio-temporal model. Include graph-construction comparisons, horizon analysis, spatial/temporal ablations, missing-data robustness, and error analysis. Uncertainty estimation is an ambitious project component and should be evaluated if implemented. Document all results, including negative results.

Before submission, check every report section, every required repository item, reproducibility from a clean environment, and the functioning application. Retain actual results and evidence for every completed requirement.
