# UM-C1 dashboard (automatically generated; descriptive evidence, not model-based confirmation)

Generated 2026-12-24 15:43 UTC. Training period only; validation and test outcomes not accessed.

Environment: NVIDIA L4 | torch 2.14.1+cu130 | CUDA 13.0

Compute units (owner-recorded): {'before': None, 'after': None}

## Execution

| experiment | state | elapsed s | peak GPU GB | figures |
|---|---|---|---|---|
| UM-C1-A Temporal intelligence | done | 126.8 | 4.25 | 10 |
| UM-C1-B Spatial intelligence | done | 33.6 | 1.81 | 10 |
| UM-C1-E Disruption intelligence | done | 9.7 | 3.65 | 9 |
| UM-C1-C Multi-task intelligence | done | 8.6 | 7.95 | 6 |
| UM-C1-D Regime intelligence | done | 7.1 | 2.37 | 6 |
| UM-C1-F Representation intelligence | done | 72.1 | 8.16 | 4 |
| UM-C1-G Predictability intelligence | done | 6.6 | 4.13 | 4 |

## 1. Candidate signals (descriptive support; need model-based confirmation)

- **D-A3** (H-A3, priority high) Same-slot previous-day lags complement the short window: median OOS R2 gain raw16+seasonal7 vs raw16: h=1: 0.0129 [0.0121,0.0137], h=2: 0.0151 [0.0144,0.0164], h=4: 0.0195 [0.0179,0.0213], h=12: 0.0317 [0.0281,0.0354]
  - next: C5 seasonal-lag channel ablation; intervention: explicit seasonal-lag channels; confounding: residual weekly level shifts
- **D-A4** (H-A4, priority high) Raw dependence is largely seasonal: median seasonal-Poisson-null share of raw lag-1 ACF 0.77; raw lag-1 0.286 vs residual 0.140
  - next: C3 seasonal-reference baseline; intervention: report deseasonalised diagnostics; seasonal reference as baseline input; confounding: 
- **D-C1** (H-C1, priority high) Departures and arrivals share deseasonalised variation: median hourly residual corr(dep, arr) after removing the network factor: discovery [0.24723247438669205, 0.2373466409742832, 0.25530076026916504], confirmation [0.26525887846946716, 0.25667151287198064, 0.2774739693850279]; without factor removal [0.39915864169597626, 0.37944735363125803, 0.4176249422132969]; raw hourly [0.5565460026264191, 0.5318481624126434, 0.5774451479315758]
  - next: C5 shared vs separate flow heads; intervention: shared flow encoder for departures and arrivals; confounding: shared exogenous demand (weather, events)
- **D-C2** (H-C2, priority high) Inventory state censors flows (empty -> fewer departures, full -> fewer arrivals): confirmation, daytime, h=15 min: departures relative residual empty minus mid-fill [-0.6086402903867018, -0.6295948538273328, -0.5893577568226879]; arrivals full minus mid-fill [-0.435746163471766, -0.45969594035705397, -0.4113220962962671]; h=180 min: dep [-0.10705083085831336, -0.12608588083577296, -0.09131066947077532], arr [-0.06496019772419592, -0.07373097593805394, -0.05569592322151648]
  - next: C5 flow model with vs without status inputs; intervention: feed inventory/fill state into flow heads; censoring-aware flow loss; confounding: empty/full stations are selected by demand imbalance; residual uses calendar reference only
- **D-E2** (H-E2, priority high) OD-coupled versus geographic neighbour response: OD 0.0880 vs geo 0.2831; difference -0.1951 [-0.2306269370322744, -0.16194844322437846]
  - next: C5 compare geo vs OD neighbourhoods for disruption edges; intervention: OD-weighted disruption propagation; confounding: OD neighbours are farther on average
- **D-E4** (H-E4, priority high) Reported closures, stale feeds and other flags are different mechanisms: own trips O/E (discovery): reported_closed [0.08503785000328096, 0.06693232197944463, 0.11092383253440243], stale_only [0.014580178578126018, 0.00960367968630444, 0.02380107462750736], operational [1.0063625661823687, 1.0045293527313297, 1.0081440278645424]; by closure class {'closed flicker <1h': [0.6430830264675852, 0.6155027066258547, 0.6709692427092112], 'closed 1-4h': [0.11724693466044628, 0.10238101232099484, 0.13102295905935304], 'closed 4-24h': [0.0845959806258138, 0.07095521408891883, 0.10145382851579285], 'closed >=24h': [0.003017603561985613, 0.0020245773544858483, 0.004307687604313181]}
  - next: C5 single vs factorised reliability encoding; intervention: separate reliability channels (closure vs staleness) rather than one unreliability flag; confounding: expected flow from a discovery reference fitted on all valid steps
- **D-F1** (H-F1, priority high) Compact multi-resolution pyramid retains linear history information: multires_42 / raw_672 median skill ratio: h=1: 1.174, h=2: 1.191, h=4: 1.180, h=12: 1.163
  - next: C5 raw-672 vs multires-42 input at matched model; intervention: multi-scale (raw recent + hourly + daily) input channels / patching; confounding: linear information only; nonlinear models may use detail differently
- **D-F3** (H-F3, priority high) Event-based status features add information: h=1: +fill over class 0.0617 [0.0597,0.0638], +time_in_state over +fill 0.0089 [0.0083,0.0096], +time_since_closure over +time_in_state -0.0002 [-0.0002,-0.0001], +stale_flag over +time_since_closure -0.0012 [-0.0014,-0.0010]; h=2: +fill over class 0.0721 [0.0701,0.0742], +time_in_state over +fill 0.0104 [0.0096,0.0112], +time_since_closure over +time_in_state -0.0001 [-0.0002,-0.0001], +stale_flag over +time_since_closure -0.0011 [-0.0013,-0.0010]; h=4: +fill over class 0.0747 [0.0727,0.0768], +time_in_state over +fill 0.0106 [0.0098,0.0116], +time_since_closure over +time_in_state -0.0002 [-0.0002,-0.0001], +stale_flag over +time_since_closure -0.0010 [-0.0012,-0.0009]; h=12: +fill over class 0.0552 [0.0528,0.0578], +time_in_state over +fill 0.0101 [0.0089,0.0113], +time_since_closure over +time_in_state -0.0003 [-0.0004,-0.0002], +stale_flag over +time_since_closure -0.0008 [-0.0009,-0.0007]
  - next: C5 status head with/without event features; intervention: time-in-state, time-since-closure and staleness channels; confounding: plug-in tables pooled over stations
- **D-G1** (H-G1, priority high) 15-min station flows are noise-dominated around the calendar reference: median Poisson share of residual variance: discovery [0.7826657295227051, 0.7686038017272949, 0.7973094582557678], confirmation [0.8104775846004486, 0.7989928871393204, 0.8186606138944625]
  - next: C3 baseline headroom analysis; intervention: report flow gains by activity stratum; expect small 15-min MAE headroom; confounding: in-block reference absorbs some signal; proxy, not an irreducible-error bound
- **D-G3** (H-G3, priority high) Status persistence by horizon: P(same class): h=1: 0.963, h=2: 0.949, h=4: 0.933, h=8: 0.914, h=12: 0.902, h=24: 0.876, h=48: 0.859, h=96: 0.879; CE (bits) class+hour vs hour-only on confirmation: h=1: 0.246/0.519, h=2: 0.304/0.519, h=4: 0.359/0.519, h=8: 0.413/0.519, h=12: 0.444/0.519, h=24: 0.492/0.519, h=48: 0.515/0.520, h=96: 0.482/0.521
  - next: C3 persistence baseline + transition subgroup; intervention: persistence baseline mandatory; evaluate transitions separately; confounding: 
- **D-B3** (H-B3, priority medium) Raw spatial correlation is inflated by shared seasonality: median raw minus residual hourly correlation within 1 km: 0.184; all pairs 0.173
  - next: C5 raw-corr vs residual-corr graph; intervention: build correlation graphs on deseasonalised residuals only; confounding: 
- **D-C3** (H-C3, priority medium) Inventory information for status decays with horizon: gain of fill bin over class (bits, confirmation): h=1: [0.06172794215758204, 0.05971738334579326, 0.06381607221990473], h=2: [0.07213778307853394, 0.07008164308761498, 0.07421004584511529], h=4: [0.07472304055818013, 0.07266346925625872, 0.07679746921251106], h=12: [0.055200014935307073, 0.05279542767111151, 0.05781679004697025]
  - next: C5 per-horizon vs shared status head; intervention: horizon-specific status heads; confounding: 
- **D-C5** (H-C2, priority medium) Inventory balance discrepancies: 16261575 consecutive fresh-observation pairs; share zero 0.483; |r|>=3 0.0649; |r|>=10 0.0020; lag-1 corr -0.308; daily |net|/sum|r| 0.058
  - next: C4 residual analysis of baseline status errors around large discrepancies; intervention: inventory-consistency features (residual since last fresh observation); confounding: timing mismatch between trip bins and status sampling; ebike/dock reporting; not confirmed rebalancing
- **D-E3** (H-E3, priority medium) Spatial decay of disruption-associated change: rings (during) {'0.0-0.25 km': [0.38177352445903256, 0.3115434976168217, 0.46082302851069445], '0.25-0.5 km': [0.20158134504814576, 0.1574241822054026, 0.24447185476089728], '0.5-1.0 km': [0.12469148481652281, 0.09384296179376521, 0.15588464277988723], '1.0-2.0 km': [0.08919454325795713, 0.06457482785649156, 0.11516220328156328]}; near minus 1-2 km 0.1430 [0.11220771178397786, 0.1719921554440262]
  - next: C5 receptive-field ablation for closure edges; intervention: distance-decayed disruption kernel; confounding: ring samples capped at 12 stations per ring per event
- **D-F4** (H-F4/H5, priority medium) Sensitivity to a missing last hour: relative skill loss at h=15 min when the last 4 bins are unavailable: raw_16: 0.356, raw_96: 0.198, multires_42: 0.184, raw16+seasonal_7: 0.216
  - next: C5 masked-input robustness test; intervention: missingness-aware inputs (masks + age) and gap-robust representation; confounding: 
- **D-G2** (H-G2, priority medium) Overdispersion relative to Poisson: median dispersion index: discovery [1.278830647468567, 1.2565597325563431, 1.3015318393707276], confirmation [1.2345236539840698, 1.2221960797905922, 1.2525103092193604]; excess zero fraction {'discovery': [0.02355295419692993, 0.021471500396728516, 0.025882513448596], 'confirmation': [0.02120022475719452, 0.01986013874411583, 0.021937623620033264]}
  - next: C3/C5 Poisson vs NB loss at matched model; intervention: count likelihood (negative binomial / zero-inflated) as candidate loss; confounding: 
- **D-G5** (H-G5, priority medium) Station difficulty groups: k=3, sizes [581, 565, 54], silhouette 0.351, consistency 0.88
  - next: C2 subgroup definitions frozen for validation; intervention: evaluation subgroups and per-group diagnostics; confounding: 

## 2. Inconclusive (hypotheses kept open)

- **D-B1** (H-B1, priority high) OD graph complements geographic proximity: Jaccard(geo,OD)=0.155; confirmation factor-adjusted corr of OD edges 0.040 vs distance-matched 0.027 (diff 0.013 [0.011,0.015]); geo edges diff 0.003
- **D-E1** (H-E1, priority high) Neighbour flow change during reported closures: geo neighbours (<=1 km, 5-NN): relative DiD during closure [0.2831489418652984, 0.23765208981309405, 0.33231374327898955]; pre-period [0.09885896544733616, 0.07024607170115454, 0.125864616070764]; discovery [0.22496843079895246, 0.1694733498721357, 0.2772579089380548], confirmation [0.37575706897963224, 0.3028330731247352, 0.45143455054954323]; placebo event times [0.0030980044526638696, -0.02157485688865283, 0.02742228957902245]; geo minus far control 0.2137 [0.17872693317540628, 0.25225790537431864]; eligible events 1096
- **D-A2** (H-A2, priority medium) Station temporal-dependence groups: k=2, sizes [691, 509], silhouette 0.497, D-centroid consistency on C 0.64, ARI 0.50
- **D-F5** (H-F5, priority medium) Stable station behavioural profiles: re-identification of confirmation profiles from discovery PCA-10: 0.154; raw 0.360; median cosine 0.933

## 3. Negative / rejected

- **D-A1** (H-A1, priority high) Lookback knee differs by horizon: median OOS lookback knee h=1: 96 steps, h=12: 96 steps; blocks {'B1->B2': {'1': 16.0, '2': 16.0, '4': 96.0, '12': 96.0}, 'B2->B3': {'1': 64.0, '2': 96.0, '4': 96.0, '12': 96.0}, 'B3->B4': {'1': 16.0, '2': 16.0, '4': 16.0, '12': 96.0}}
- **D-C4** (H-C3/H-C4, priority high) Recent flow anomalies add status information beyond inventory: gain of last-hour net-flow residual tercile over class+fill (bits): h=1: [0.0028072269939297123, 0.0025852494219575717, 0.0030468694290008242], h=2: [0.003229105453871367, 0.00297231566647039, 0.003512810486277578], h=4: [0.0037712550903876707, 0.0034767239425957013, 0.004108657923362553], h=12: [0.004320074942552654, 0.003898720934387394, 0.004763569937671877]
- **D-G4** (H-G4/H5, priority high) Stale origins carry less status information: CE h=60 min stale 0.241 vs fresh 0.361 bits; diff [-0.11935556315032803, -0.1312065427171196, -0.10841152148680726]
- **D-A5** (H-A1/H5, priority medium) Temporal dependence sensitivity to unreliable status periods: median |delta lag-1 ACF| operational-only vs all valid 0.0007; 1.8% stations > 0.05
- **D-B2** (H-B2, priority medium) Distant behaviourally coupled station pairs: 81.0% of discovery residual-corr top-10 edges are > 2 km; 50.0% of all such edges are > 2 km and exceed a distance-matched control on confirmation; stations with a far (>2 km) partner stronger than their 10-nearest median: 99.1%; far-edge confirmation diff vs matched 0.019043517508814275 CI [0.016971918448724838, 0.021041555754453843]
- **D-B4** (H-B4/H-D1, priority medium) Regime-dependent spatial dependence: mean within-regime split-half Jaccard 0.089 vs between-regime 0.057
- **D-D1** (H-D1, priority medium) Short-term dependence differs by time of day: median station difference in pooled lag-1 residual ACF: discovery [0.06630150973796844, 0.05999523364007473, 0.07702817022800446], confirmation [0.020719442516565323, 0.015124848950654269, 0.029607072472572327]
- **D-D2** (H-D2, priority medium) Short-term dependence differs between high and low activity: median station difference in pooled lag-1 residual ACF: discovery [0.005772113800048828, 0.0030743926763534546, 0.009134154208004475], confirmation [-0.047137802466750145, -0.0517919659614563, -0.04116027057170868]
- **D-D3** (H-D3, priority medium) Station structural changes beyond calendar and closures: 783 stations FDR-significant (65.2%); 335 with shift >= 0.25 log-share; 278 gradual drifts (step not better than linear trend); 13 abrupt and coincident with closure-fraction change; abrupt unexplained 3.7%
- **D-B5** (H-B1, priority low) Nonlinear pairwise dependence beyond linear correlation: screened 31501 pairs (2.19% of ordered pairs); median null-corrected MI edges 0.0536 vs matched controls 0.0401 bits; Gaussian-implied 0.0664; pairs with MI > 2x Gaussian: 16.8%
- **D-D4** (H-D1, priority low) Empirical day regimes vs calendar regimes: k=2 day-profile clusters; ARI vs workday/off-day 0.857 (discovery 0.790, confirmation 1.000); contingency [[197, 1], [10, 93]]
- **D-F2** (H-F2, priority low) Low-order Fourier truncation and short horizons: fourier96_8 / raw_96 skill ratio: h=1: 0.997, h=2: 1.020, h=4: 1.012, h=12: 1.010; fourier672_29 / raw_672: h=1: 1.187, h=2: 1.226, h=4: 1.260, h=12: 1.299

## 4. Unresolved questions / limitations

- OD graph is a full-training aggregate (cannot be refit per block from the package).
- Discovery (Nov-May) vs confirmation (May-Aug) confounds chronology with season.
- Linear-information and plug-in entropy measures are diagnostic references, not forecasting models.
- Reported closures are input-visible flags, not verified physical closures; no causal redistribution claim.

## 5. Recommendations requiring model-based confirmation

See `smallest_test` of each candidate in `discovery_register.csv`; to be planned in C2/C5 after review.
