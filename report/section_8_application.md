# Section 8 of the report: what changed

On 28 December 2026 the application was rebuilt: a local page replaced the Streamlit app. The text describing the new version is now
[section 8 of the report](REPORT.md#8-application). The text it replaced is kept below, unchanged. The application it describes is kept in
[app/previous_versions](../app/previous_versions/README.md).

## Text of 27 December 2026, no longer current

`app/` is a Streamlit historical-replay application: a map of the 1,200 station identities, origin and horizon selectors,
departures/arrivals forecasts, normal/empty/full probabilities, actual-versus-predicted traces, availability and missing-input
indicators (network feed q, last flow bin, status observed / stale / closure, report age), model information and limitations.
`app/prepare.py` runs the frozen pipeline on CPU for August 2025 (F4 development month; profile frozen at row 26208), checks the
checkpoint hashes against the C7 freeze manifest and validates outputs against the saved development predictions (counts
|Δ| ≤ 0.02 + 0.02|ref|, probabilities ≤ 0.02 on ≥ 99.9% of cells). Without validated checkpoints it shows observations only.
Real-time trip observations are not available, so the application is explicitly a replay. Screenshots: `report/figures/app/`.
User guide: `app/README.md`. **Status at the time of writing:** the frozen checkpoints and validated replay bundle were recovered by the read-only CPU export; forecast screenshots from the locally installed app are still required before final submission.
