# UM-C3B handoff (generated)

Generated 2026-12-25T22:02:24Z. C3B code 61b29299a4ca0988; C3 code 28ed78a8cd35b7d2; data c79e7e280bdf32ae; split c831b1ae5345fe16.
Completed job folders: 8 (incl. B09NR controls). Status: {"utc": "2026-12-25T22:02:10Z", "counts": {"done": 8, "skipped": 0, "failed": 0, "unavailable": 0}, "budget_stop": null, "units_spent": 9.472607083333333, "gpu_hours": 3.4698194444444446, "pending": []}

Screening only: seed 0, folds F1 and F3, no refit, <= 5 inner epochs. No significance claim; mechanisms are not confirmed by architecture-level comparisons. Official validation and test rows are never loaded.

## Provisional screening flags
| model | task | folds | rel_mae_by_fold | rel_rmse_by_fold | aggregate_criterion | note |
|---|---|---|---|---|---|---|
| B13 | arrivals | F1 | {"F1": -0.00944} | {"F1": -0.036} | False | provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not worse by more than 1%; not a significance claim (two folds); Amine decides |
| B13 | departures | F1 | {"F1": -0.01899} | {"F1": -0.03601} | True | provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not worse by more than 1%; not a significance claim (two folds); Amine decides |
| B14 | arrivals | F1 | {"F1": -0.00962} | {"F1": -0.02997} | False | provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not worse by more than 1%; not a significance claim (two folds); Amine decides |
| B14 | departures | F1 | {"F1": 0.00029} | {"F1": -0.02869} | False | provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not worse by more than 1%; not a significance claim (two folds); Amine decides |
| B15 | arrivals | F1 | {"F1": 0.04357} | {"F1": 0.01495} | False | provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not worse by more than 1%; not a significance claim (two folds); Amine decides |
| B15 | departures | F1 | {"F1": 0.04917} | {"F1": 0.0156} | False | provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not worse by more than 1%; not a significance claim (two folds); Amine decides |

## Full-population metrics
| model | task | fold | horizon | mae | rmse | wape | station_macro_nmae | poisson_deviance | n |
|---|---|---|---|---|---|---|---|---|---|
| B09NR | arrivals | F1 | 1 | 0.6564 | 1.16 | 0.7005 | 1.54 | 0.9375 | 3.571e+06 |
| B09NR | arrivals | F1 | 2 | 0.6685 | 1.188 | 0.7135 | 1.55 | 0.9663 | 3.57e+06 |
| B09NR | arrivals | F1 | 4 | 0.6799 | 1.222 | 0.726 | 1.566 | 0.9992 | 3.568e+06 |
| B09NR | arrivals | F1 | 12 | 0.6948 | 1.277 | 0.7422 | 1.547 | 1.059 | 3.558e+06 |
| B09NR | departures | F1 | 1 | 0.6492 | 1.156 | 0.6911 | 1.508 | 0.9334 | 3.571e+06 |
| B09NR | departures | F1 | 2 | 0.662 | 1.184 | 0.7049 | 1.522 | 0.9689 | 3.57e+06 |
| B09NR | departures | F1 | 4 | 0.6759 | 1.214 | 0.7199 | 1.538 | 1.001 | 3.568e+06 |
| B09NR | departures | F1 | 12 | 0.6999 | 1.272 | 0.7457 | 1.553 | 1.059 | 3.558e+06 |
| B13 | arrivals | F1 | 1 | 0.6481 | 1.122 | 0.6916 | 1.535 | 0.8948 | 3.571e+06 |
| B13 | arrivals | F1 | 2 | 0.6571 | 1.144 | 0.7014 | 1.539 | 0.9179 | 3.57e+06 |
| B13 | arrivals | F1 | 4 | 0.6731 | 1.173 | 0.7188 | 1.57 | 0.9441 | 3.568e+06 |
| B13 | arrivals | F1 | 12 | 0.6961 | 1.234 | 0.7435 | 1.585 | 1.004 | 3.558e+06 |
| B13 | departures | F1 | 1 | 0.6346 | 1.115 | 0.6755 | 1.487 | 0.8831 | 3.571e+06 |
| B13 | departures | F1 | 2 | 0.6493 | 1.143 | 0.6913 | 1.509 | 0.917 | 3.57e+06 |
| B13 | departures | F1 | 4 | 0.6628 | 1.169 | 0.706 | 1.526 | 0.9473 | 3.568e+06 |
| B13 | departures | F1 | 12 | 0.6896 | 1.225 | 0.7346 | 1.562 | 1.008 | 3.558e+06 |
| B14 | arrivals | F1 | 1 | 0.6566 | 1.128 | 0.7006 | 1.568 | 0.8996 | 3.571e+06 |
| B14 | arrivals | F1 | 2 | 0.6601 | 1.147 | 0.7046 | 1.561 | 0.9225 | 3.57e+06 |
| B14 | arrivals | F1 | 4 | 0.6662 | 1.172 | 0.7114 | 1.565 | 0.9475 | 3.568e+06 |
| B14 | arrivals | F1 | 12 | 0.6906 | 1.255 | 0.7376 | 1.586 | 1.021 | 3.558e+06 |
| B14 | departures | F1 | 1 | 0.65 | 1.119 | 0.6919 | 1.542 | 0.8898 | 3.571e+06 |
| B14 | departures | F1 | 2 | 0.6605 | 1.147 | 0.7033 | 1.554 | 0.9222 | 3.57e+06 |
| B14 | departures | F1 | 4 | 0.6738 | 1.175 | 0.7177 | 1.577 | 0.9535 | 3.568e+06 |
| B14 | departures | F1 | 12 | 0.7037 | 1.248 | 0.7497 | 1.609 | 1.026 | 3.558e+06 |
| B15 | arrivals | F1 | 1 | 0.6894 | 1.192 | 0.7356 | 1.607 | 0.9551 | 3.571e+06 |
| B15 | arrivals | F1 | 2 | 0.6929 | 1.201 | 0.7396 | 1.611 | 0.9678 | 3.57e+06 |
| B15 | arrivals | F1 | 4 | 0.7117 | 1.235 | 0.76 | 1.636 | 0.9963 | 3.568e+06 |
| B15 | arrivals | F1 | 12 | 0.7232 | 1.292 | 0.7725 | 1.625 | 1.055 | 3.558e+06 |
| B15 | departures | F1 | 1 | 0.682 | 1.179 | 0.726 | 1.596 | 0.9493 | 3.571e+06 |
| B15 | departures | F1 | 2 | 0.6942 | 1.198 | 0.7392 | 1.621 | 0.9696 | 3.57e+06 |
| B15 | departures | F1 | 4 | 0.713 | 1.23 | 0.7595 | 1.648 | 0.9987 | 3.568e+06 |
| B15 | departures | F1 | 12 | 0.7298 | 1.295 | 0.7775 | 1.647 | 1.068 | 3.558e+06 |

## Training
| model | task | fold | seconds | train_seconds | best_epoch | epochs_inner | stop_reason | best_holdout_loss | micro_batch | n_params | optimizer_updates | amp_skipped_steps | nonfinite_grad_steps | clipped_steps | peak_alloc_gb | peak_reserved_gb | host_rss_peak_gb | selected_epoch | selection_matches_c3b_cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B09NR | arrivals | F1 | 34.78 | nan | nan | nan | nan | nan | nan | 33284 | nan | nan | nan | nan | nan | nan | nan | 5 | False |
| B09NR | departures | F1 | 28.21 | nan | nan | nan | nan | nan | nan | 33284 | nan | nan | nan | nan | nan | nan | nan | 5 | False |
| B13 | arrivals | F1 | 2214 | 2147 | 2 | 3 | epoch_cap | 0.2212 | 16 | 1247940 | 3006 | 0 | 0 | 17 | 8.186 | 14.43 | 3.89 | nan | nan |
| B13 | departures | F1 | 2207 | 2140 | 3 | 3 | epoch_cap_still_improving | 0.2311 | 16 | 1247940 | 3006 | 0 | 0 | 14 | 8.187 | 14.37 | 3.909 | nan | nan |
| B14 | arrivals | F1 | 2561 | 2472 | 3 | 3 | epoch_cap_still_improving | 0.2315 | 16 | 131236 | 3006 | 0 | 0 | 9 | 9.325 | 13.54 | 4.029 | nan | nan |
| B14 | departures | F1 | 2559 | 2469 | 3 | 3 | epoch_cap_still_improving | 0.2388 | 16 | 131236 | 3006 | 0 | 0 | 8 | 9.325 | 13.54 | 4.017 | nan | nan |
| B15 | arrivals | F1 | 1306 | 1273 | 3 | 3 | epoch_cap_still_improving | 0.2478 | 16 | 146212 | 3006 | 0 | 0 | 3 | 4.359 | 5.859 | 4.021 | nan | nan |
| B15 | departures | F1 | 1307 | 1274 | 3 | 3 | epoch_cap_still_improving | 0.2572 | 16 | 146212 | 3006 | 2 | 2 | 2 | 4.359 | 5.859 | 4.035 | nan | nan |

## Learned graphs
| model | task | fold | checkpoint | epoch | n | self_weight_mean | density_gt_uniform | density_gt_1e3 | weight_quantiles | row_entropy_mean | effective_neighbours_median | in_strength_cv | in_strength_max_over_mean | symmetry | top5_mass | top10_mass | mass_weighted_distance_km | top10_median_distance_km | all_pairs_median_distance_km | mass_on_geographic_edges | top10_overlap_with_geographic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B14 | arrivals | F1 | best | 3 | 1200 | 0.0006145 | 0.07711 | 0.0691 | [3.775681101103601e-09, 1.6203402992687188e-05, 0.0005289268330670916, 0.013407375235110522, 0.12957770922779577, 0.9424442648887634] | 3.588 | 36.18 | 1.216 | 15.67 | 0.9529 | 0.5138 | 0.6335 | 6.154 | 6.04 | 6.007 | 0.00699 | 0.0075 |
| B14 | arrivals | F1 | last | 3 | 1200 | 0.0006145 | 0.07711 | 0.0691 | [3.775681101103601e-09, 1.6203402992687188e-05, 0.0005289268330670916, 0.013407375235110522, 0.12957770922779577, 0.9424442648887634] | 3.588 | 36.18 | 1.216 | 15.67 | 0.9529 | 0.5138 | 0.6335 | 6.154 | 6.04 | 6.007 | 0.00699 | 0.0075 |
| B14 | departures | F1 | best | 3 | 1200 | 0.0005548 | 0.07478 | 0.06686 | [3.827027583724885e-09, 1.677870204730425e-05, 0.0005050222855061295, 0.012952795205637817, 0.13038557894526348, 0.9599084258079529] | 3.496 | 34.09 | 1.349 | 12.42 | 0.9553 | 0.5329 | 0.6492 | 6.089 | 5.983 | 6.007 | 0.009513 | 0.009667 |
| B14 | departures | F1 | last | 3 | 1200 | 0.0005548 | 0.07478 | 0.06686 | [3.827027583724885e-09, 1.677870204730425e-05, 0.0005050222855061295, 0.012952795205637817, 0.13038557894526348, 0.9599084258079529] | 3.496 | 34.09 | 1.349 | 12.42 | 0.9553 | 0.5329 | 0.6492 | 6.089 | 5.983 | 6.007 | 0.009513 | 0.009667 |
| B15 | arrivals | F1 | best | 3 | 1200 | 0.2281 | 0.09262 | 0.08177 | [1.6739886386785141e-12, 3.668331555672921e-05, 0.0007399474212434148, 0.01083864628337324, 0.06701885801553498, 0.7445867657661438] | 3.763 | 61.28 | 1.208 | 12.55 | 0.5274 | 0.2832 | 0.3666 | 5.898 | 5.78 | 6.007 | 0.007994 | 0.011 |
| B15 | arrivals | F1 | last | 3 | 1200 | 0.2281 | 0.09262 | 0.08177 | [1.6739886386785141e-12, 3.668331555672921e-05, 0.0007399474212434148, 0.01083864628337324, 0.06701885801553498, 0.7445867657661438] | 3.763 | 61.28 | 1.208 | 12.55 | 0.5274 | 0.2832 | 0.3666 | 5.898 | 5.78 | 6.007 | 0.007994 | 0.011 |
| B15 | departures | F1 | best | 3 | 1200 | 0.2229 | 0.09339 | 0.08258 | [3.432521628043972e-12, 3.8964830309851095e-05, 0.000751057959860191, 0.010743920877575875, 0.06914581588655666, 0.5734372138977051] | 3.784 | 63.71 | 1.213 | 9.989 | 0.5328 | 0.2861 | 0.37 | 5.913 | 5.805 | 6.007 | 0.008219 | 0.01042 |
| B15 | departures | F1 | last | 3 | 1200 | 0.2229 | 0.09339 | 0.08258 | [3.432521628043972e-12, 3.8964830309851095e-05, 0.000751057959860191, 0.010743920877575875, 0.06914581588655666, 0.5734372138977051] | 3.784 | 63.71 | 1.213 | 9.989 | 0.5328 | 0.2861 | 0.37 | 5.913 | 5.805 | 6.007 | 0.008219 | 0.01042 |

## Residual complementarity
| task | fold | horizon | model_a | model_b | n | residual_corr | abs_error_corr | a_better_share |
|---|---|---|---|---|---|---|---|---|
| arrivals | F1 | 1 | B09NR | B13 | 3571200 | 0.9354 | 0.9182 | 0.4853 |
| arrivals | F1 | 2 | B09NR | B13 | 3570000 | 0.9414 | 0.9256 | 0.4774 |
| arrivals | F1 | 4 | B09NR | B13 | 3567600 | 0.9359 | 0.9176 | 0.4979 |
| arrivals | F1 | 12 | B09NR | B13 | 3558000 | 0.9376 | 0.9216 | 0.5343 |
| arrivals | F1 | 1 | B09NR | B14 | 3571200 | 0.9409 | 0.9222 | 0.5465 |
| arrivals | F1 | 2 | B09NR | B14 | 3570000 | 0.9491 | 0.9346 | 0.5253 |
| arrivals | F1 | 4 | B09NR | B14 | 3567600 | 0.9508 | 0.938 | 0.5168 |
| arrivals | F1 | 12 | B09NR | B14 | 3558000 | 0.9623 | 0.9536 | 0.5594 |
| arrivals | F1 | 1 | B09NR | B15 | 3571200 | 0.91 | 0.8808 | 0.5282 |
| arrivals | F1 | 2 | B09NR | B15 | 3570000 | 0.9181 | 0.8916 | 0.5229 |
| arrivals | F1 | 4 | B09NR | B15 | 3567600 | 0.9142 | 0.8846 | 0.5406 |
| arrivals | F1 | 12 | B09NR | B15 | 3558000 | 0.9465 | 0.9307 | 0.5867 |
| arrivals | F1 | 1 | B13 | B14 | 3571200 | 0.9556 | 0.9425 | 0.5532 |
| arrivals | F1 | 2 | B13 | B14 | 3570000 | 0.9629 | 0.9519 | 0.5407 |
| arrivals | F1 | 4 | B13 | B14 | 3567600 | 0.959 | 0.9462 | 0.5079 |
| arrivals | F1 | 12 | B13 | B14 | 3558000 | 0.9409 | 0.9263 | 0.5165 |
| arrivals | F1 | 1 | B13 | B15 | 3571200 | 0.926 | 0.9043 | 0.5478 |
| arrivals | F1 | 2 | B13 | B15 | 3570000 | 0.9372 | 0.9174 | 0.5523 |
| arrivals | F1 | 4 | B13 | B15 | 3567600 | 0.9347 | 0.9144 | 0.551 |
| arrivals | F1 | 12 | B13 | B15 | 3558000 | 0.9252 | 0.9097 | 0.5523 |
| arrivals | F1 | 1 | B14 | B15 | 3571200 | 0.9222 | 0.9004 | 0.4993 |
| arrivals | F1 | 2 | B14 | B15 | 3570000 | 0.9296 | 0.9079 | 0.511 |
| arrivals | F1 | 4 | B14 | B15 | 3567600 | 0.9227 | 0.8975 | 0.5368 |
| arrivals | F1 | 12 | B14 | B15 | 3558000 | 0.9469 | 0.9312 | 0.5348 |
| departures | F1 | 1 | B09NR | B13 | 3571200 | 0.9466 | 0.9326 | 0.4636 |
| departures | F1 | 2 | B09NR | B13 | 3570000 | 0.9513 | 0.9382 | 0.4707 |
| departures | F1 | 4 | B09NR | B13 | 3567600 | 0.9489 | 0.9355 | 0.4757 |
| departures | F1 | 12 | B09NR | B13 | 3558000 | 0.9525 | 0.9406 | 0.5044 |
| departures | F1 | 1 | B09NR | B14 | 3571200 | 0.9507 | 0.9324 | 0.5643 |
| departures | F1 | 2 | B09NR | B14 | 3570000 | 0.9562 | 0.941 | 0.5664 |
| departures | F1 | 4 | B09NR | B14 | 3567600 | 0.9553 | 0.9409 | 0.5711 |
| departures | F1 | 12 | B09NR | B14 | 3558000 | 0.9636 | 0.953 | 0.5857 |
| departures | F1 | 1 | B09NR | B15 | 3571200 | 0.9158 | 0.89 | 0.5631 |
| departures | F1 | 2 | B09NR | B15 | 3570000 | 0.9185 | 0.8911 | 0.577 |
| departures | F1 | 4 | B09NR | B15 | 3567600 | 0.9234 | 0.8951 | 0.5889 |
| departures | F1 | 12 | B09NR | B15 | 3558000 | 0.9497 | 0.9348 | 0.6031 |
| departures | F1 | 1 | B13 | B14 | 3571200 | 0.9611 | 0.9481 | 0.591 |
| departures | F1 | 2 | B13 | B14 | 3570000 | 0.9669 | 0.9564 | 0.5805 |
| departures | F1 | 4 | B13 | B14 | 3567600 | 0.967 | 0.9568 | 0.5837 |
| departures | F1 | 12 | B13 | B14 | 3558000 | 0.9662 | 0.9563 | 0.5768 |
| departures | F1 | 1 | B13 | B15 | 3571200 | 0.9319 | 0.9108 | 0.5949 |
| departures | F1 | 2 | B13 | B15 | 3570000 | 0.9353 | 0.9137 | 0.6045 |
| departures | F1 | 4 | B13 | B15 | 3567600 | 0.9306 | 0.9075 | 0.6141 |
| departures | F1 | 12 | B13 | B15 | 3558000 | 0.9424 | 0.9272 | 0.5972 |
| departures | F1 | 1 | B14 | B15 | 3571200 | 0.927 | 0.9078 | 0.5176 |
| departures | F1 | 2 | B14 | B15 | 3570000 | 0.9333 | 0.9137 | 0.5327 |
| departures | F1 | 4 | B14 | B15 | 3567600 | 0.9308 | 0.9094 | 0.5391 |
| departures | F1 | 12 | B14 | B15 | 3558000 | 0.9457 | 0.9314 | 0.53 |

## Figures
- figures/c3b_01_mae_vs_control.png
- figures/c3b_02_holdout_curves.png
- figures/c3b_03_adaptive_graph_distance.png
- figures/c3b_04_oversmoothing.png

## Profiling
See profile/PROFILING_REPORT.md.

## References and deviations
- B13: Yu, Yin, Zhu (2018). Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting. IJCAI 2018, pp. 3634-3640. arXiv:1709.04875 | https://github.com/VeritasYin/STGCN_IJCAI-18 (official TensorFlow)
- B14: Wu, Pan, Long, Jiang, Zhang (2019). Graph WaveNet for Deep Spatial-Temporal Graph Modeling. IJCAI 2019, pp. 1907-1913. arXiv:1906.00121 | https://github.com/nnzhan/Graph-WaveNet (official PyTorch)
- B15: Bai, Yao, Li, Wang, Wang (2020). Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting. NeurIPS 2020. arXiv:2007.02842 | https://github.com/LeiBAI/AGCRN (official PyTorch)
- common: Input window 96 steps (24 h) and 32 C3 input channels for all three models, identical to the B09 GRU comparator (papers: 12 steps of speed/flow).
- common: Direct four-horizon output through the C3 head (MLP on the final representation + static and target-calendar context), identical to B09; the papers use a 1x1 convolution / fully connected output over 12 consecutive horizons.
- common: Masked Poisson NLL on counts (C3 loss contract); the papers use MAE / L1 or L2 on normalised speeds.
- common: Effective batch 16 origins x 1,200 stations, Adam 1e-3, no weight decay, gradient clip 1.0, fp16 autocast: the C3 settings, not the paper settings (batch 50/64, lr schedules).
- common: No dropout (C3 portfolio has none; keeps gradient accumulation exactly equivalent across micro-batch sizes).
- common: Diagnostic protocol: at most 5 inner epochs, patience 2, no refit, checkpoint selected on the inner holdout only.
- B13: Two ST-Conv blocks (64, 16, 64) as in the paper; Kt = 3, Ks = 3 Chebyshev on the C0 static distance kNN Gaussian graph (symmetric, 10-17 neighbours) with exact lambda_max; temporal output layer (kernel 88, GLU) + layer norm, then the C3 head replaces the paper's sigmoid 1x1 convolution + fully connected layer.
- B13: Graph propagation as a dense (N x N) matrix product on tensor cores by default; an exact sparse neighbour-gather implementation is profiled as the alternative (prop='sparse'). Both compute the same operator.
- B14: One stack of 7 gated dilated layers, kernel 2, dilations (1, 2, 4, 8, 16, 32, 32): receptive field 96 = window, so the representation of the last step sees the whole window (paper: 4 blocks x (1, 2), receptive field 13 for 12 inputs).
- B14: Residual / dilation 32, skip 64, end 128 channels (paper 32 / 32 / 256 / 512): compact as required by the brief.
- B14: The C0 distance graph is symmetric, so the forward and backward transition matrices are identical: one fixed support D^-1 A plus the adaptive support softmax(relu(E1 E2^T)), diffusion order 2 (paper: two transition supports + adaptive).
- B14: The last layer's graph convolution and residual branch are not computed: their output is unused in the official code (only the skip sum feeds the output), so outputs are identical and the dead parameters are absent.
- B14: LayerNorm over channels instead of BatchNorm2d (batch statistics would depend on the memory-dependent micro-batch size).
- B14: Node embeddings dimension 10, initialised N(0, 1) as in the official code; dense adaptive adjacency, no top-k sparsification.
- B14: Fixed transition support propagated densely by default; prop='sparse' is the exact neighbour-gather alternative (profiled).
- B14: Diffusion follows the paper's equation (P x, A x: row i aggregates over j); the official code's einsum aggregates with the transposed matrices.
- B15: One AGCRN layer, hidden 32, embedding 10, Chebyshev order 2 (supports I and softmax(relu(E E^T))) (paper: 2 layers, hidden 64, embedding 10 for PEMS04).
- B15: Node-specific weights and the adaptive support are generated once per forward pass and reused at every recurrent step (mathematically identical to recomputing them per step; never cached across optimizer updates).
- B15: Output from the last hidden state through the C3 head (paper: 1x1 convolution over the last hidden state).
