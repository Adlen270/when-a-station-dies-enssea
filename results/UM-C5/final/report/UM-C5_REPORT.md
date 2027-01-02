# UM-C5 report (development folds F1-F4 only; official validation and test untouched)

Principal jobs completed: 36/36. Comparisons use exact day statistics on identical evaluation keys; models with fewer than four completed folds are not compared. Single seed (0): no seed-robustness claim.


## Job status

| model | task | fold | status | seconds | train_seconds | eval_seconds | n_params | best_epoch | epochs_inner | epochs_refit | stop_reason | micro_batch | peak_reserved_gb | optimizer_updates | amp_skipped_steps | capacity | epoch_cap | patience | cap_reached_still_improving | best_holdout_loss | inner_seconds | refit_seconds | predict_seconds | perf_hash | key_identity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | departures | F1 | done | 423.03 | 402.72 | 20.31 | 36241 | 1 | 3 | 1 | early_stop_patience | 16 | 10.466796875 | 4092 | 0 | reduced | 4 | 2 | False | 0.23536467651407494 | 286.7 | 99.9 | 8.4 | 84585afbeaf8bceb | True |
| A1 | departures | F2 | done | 949.94 | 930.2 | 19.74 | 36241 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 12.376953125 | 9840 | 1 | reduced | 4 | 2 | True | 0.32685942013430325 | 452.5 | 468.3 | 8.1 | 84585afbeaf8bceb | True |
| A1 | departures | F3 | done | 949.99 | 929.27 | 20.72 | 36241 | 3 | 4 | 3 | epoch_cap | 16 | 12.376953125 | 9828 | 1 | reduced | 4 | 2 | False | 0.2408616103610096 | 518.5 | 400.8 | 8.4 | 84585afbeaf8bceb | True |
| A1 | departures | F4 | done | 1217.69 | 1197.3 | 20.39 | 36241 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 12.376953125 | 12768 | 2 | reduced | 4 | 2 | True | 0.19189495005602586 | 585.6 | 601.6 | 8.4 | 84585afbeaf8bceb | True |
| A1 | arrivals | F1 | done | 711.69 | 691.37 | 20.32 | 36241 | 3 | 4 | 3 | epoch_cap | 16 | 12.376953125 | 7266 | 0 | reduced | 4 | 2 | False | 0.22382666383592076 | 382.8 | 299.8 | 8.4 | 84585afbeaf8bceb | True |
| A1 | arrivals | F2 | done | 483.03 | 463.11 | 19.92 | 36241 | 1 | 3 | 1 | early_stop_patience | 16 | 12.376953125 | 4836 | 0 | reduced | 4 | 2 | False | 0.31909817555492176 | 338.0 | 116.6 | 8.1 | 84585afbeaf8bceb | True |
| A1 | arrivals | F3 | done | 1080.27 | 1059.63 | 20.64 | 36241 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 12.376953125 | 11280 | 1 | reduced | 4 | 2 | True | 0.2368391064372034 | 518.5 | 532.3 | 8.4 | 84585afbeaf8bceb | True |
| A1 | arrivals | F4 | done | 1215.62 | 1195.26 | 20.37 | 36241 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 12.376953125 | 12768 | 2 | reduced | 4 | 2 | True | 0.18243545467855707 | 584.6 | 601.8 | 8.4 | 84585afbeaf8bceb | True |
| A1 | status | F1 | done | 781.14 | 695.51 | 85.63 | 36387 | 3 | 4 | 3 | epoch_cap | 16 | 12.375 | 7266 | 0 | reduced | 4 | 2 | False | 0.16272002672635383 | 383.6 | 302.8 | 8.6 | 84585afbeaf8bceb | True |
| A1 | status | F2 | done | 1010.73 | 929.27 | 81.46 | 36387 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 12.375 | 9840 | 0 | reduced | 4 | 2 | True | 0.14433892102409926 | 452.6 | 467.9 | 8.3 | 84585afbeaf8bceb | True |
| A1 | status | F3 | done | 1143.94 | 1060.03 | 83.91 | 36387 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 12.375 | 11280 | 0 | reduced | 4 | 2 | True | 0.15249595512319825 | 518.4 | 532.5 | 8.6 | 84585afbeaf8bceb | True |
| A1 | status | F4 | done | 1137.41 | 1053.85 | 83.56 | 36387 | 3 | 4 | 3 | epoch_cap | 16 | 12.375 | 11130 | 0 | reduced | 4 | 2 | False | 0.15413730249533125 | 589.5 | 455.2 | 8.7 | 84585afbeaf8bceb | True |
| A2 | departures | F1 | done | 428.75 | 410.07 | 18.68 | 35921 | 1 | 3 | 1 | early_stop_patience | 16 | 5.03125 | 4092 | 0 | reduced | 4 | 2 | False | 0.23749680751226848 | 296.6 | 101.3 | 11.8 | 84585afbeaf8bceb | True |
| A2 | departures | F2 | done | 972.37 | 954.26 | 18.11 | 35921 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 5.03125 | 9840 | 0 | reduced | 4 | 2 | True | 0.32758571802352543 | 465.9 | 476.3 | 11.5 | 84585afbeaf8bceb | True |
| A2 | departures | F3 | done | 972.19 | 953.3 | 18.89 | 35921 | 3 | 4 | 3 | epoch_cap | 16 | 5.03125 | 9828 | 0 | reduced | 4 | 2 | False | 0.24064730385945166 | 532.8 | 408.1 | 11.8 | 84585afbeaf8bceb | True |
| A2 | departures | F4 | done | 1247.85 | 1229.14 | 18.71 | 35921 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 5.03125 | 12768 | 2 | reduced | 4 | 2 | True | 0.19284000997530198 | 603.1 | 613.6 | 11.8 | 84585afbeaf8bceb | True |
| A2 | arrivals | F1 | done | 429.3 | 410.5 | 18.79 | 35921 | 1 | 3 | 1 | early_stop_patience | 16 | 5.03125 | 4092 | 0 | reduced | 4 | 2 | False | 0.22637693065869846 | 296.4 | 101.8 | 11.8 | 84585afbeaf8bceb | True |
| A2 | arrivals | F2 | done | 498.14 | 479.94 | 18.19 | 35921 | 1 | 3 | 1 | early_stop_patience | 16 | 5.03125 | 4836 | 0 | reduced | 4 | 2 | False | 0.31917517116786853 | 349.3 | 118.8 | 11.5 | 84585afbeaf8bceb | True |
| A2 | arrivals | F3 | done | 1114.9 | 1095.77 | 19.13 | 35921 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 5.03125 | 11280 | 2 | reduced | 4 | 2 | True | 0.23707451421353176 | 535.3 | 547.9 | 11.9 | 84585afbeaf8bceb | True |
| A2 | arrivals | F4 | done | 1248.72 | 1229.95 | 18.77 | 35921 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 5.03125 | 12768 | 2 | reduced | 4 | 2 | True | 0.1809708992784504 | 602.8 | 614.7 | 11.8 | 84585afbeaf8bceb | True |
| A2 | status | F1 | done | 795.88 | 715.36 | 80.52 | 36019 | 3 | 4 | 3 | epoch_cap | 16 | 5.029296875 | 7266 | 0 | reduced | 4 | 2 | False | 0.16111204807615132 | 396.7 | 305.9 | 12.1 | 84585afbeaf8bceb | True |
| A2 | status | F2 | done | 793.09 | 715.59 | 77.5 | 36019 | 2 | 4 | 2 | patience_exhausted_at_cap | 16 | 5.029296875 | 7296 | 0 | reduced | 4 | 2 | False | 0.1445191555152323 | 465.1 | 238.4 | 11.6 | 84585afbeaf8bceb | True |
| A2 | status | F3 | done | 1170.42 | 1090.57 | 79.84 | 36019 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 5.029296875 | 11280 | 0 | reduced | 4 | 2 | True | 0.15223287799613994 | 532.7 | 545.2 | 12.0 | 84585afbeaf8bceb | True |
| A2 | status | F4 | done | 1156.57 | 1076.11 | 80.46 | 36019 | 3 | 4 | 3 | epoch_cap | 16 | 5.029296875 | 11130 | 0 | reduced | 4 | 2 | False | 0.15407153586786287 | 603.1 | 460.4 | 12.0 | 84585afbeaf8bceb | True |
| A3 | departures | F1 | done | 416.78 | 398.25 | 18.54 | 33746 | 3 | 4 | 3 | epoch_cap | 16 | 4.85546875 | 7266 | 0 | reduced | 4 | 2 | False | 0.24066839147727953 | 221.8 | 169.4 | 6.6 | 84585afbeaf8bceb | True |
| A3 | departures | F2 | done | 549.91 | 531.6 | 18.3 | 33746 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.85546875 | 9840 | 0 | reduced | 4 | 2 | True | 0.3316706085979806 | 259.4 | 265.3 | 6.5 | 84585afbeaf8bceb | True |
| A3 | departures | F3 | done | 626.25 | 607.82 | 18.43 | 33746 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.85546875 | 11280 | 0 | reduced | 4 | 2 | True | 0.24370185991020682 | 298.9 | 301.9 | 6.6 | 84585afbeaf8bceb | True |
| A3 | departures | F4 | done | 694.75 | 676.39 | 18.36 | 33746 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.85546875 | 12768 | 1 | reduced | 4 | 2 | True | 0.1946066911766954 | 331.2 | 338.2 | 6.6 | 84585afbeaf8bceb | True |
| A3 | arrivals | F1 | done | 408.77 | 390.43 | 18.34 | 33746 | 3 | 4 | 3 | epoch_cap | 16 | 4.85546875 | 7266 | 0 | reduced | 4 | 2 | False | 0.22769424796745155 | 217.1 | 166.3 | 6.7 | 84585afbeaf8bceb | True |
| A3 | arrivals | F2 | done | 542.51 | 524.76 | 17.75 | 33746 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.85546875 | 9840 | 0 | reduced | 4 | 2 | True | 0.3198605102376634 | 256.5 | 261.4 | 6.4 | 84585afbeaf8bceb | True |
| A3 | arrivals | F3 | done | 617.94 | 599.42 | 18.52 | 33746 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.85546875 | 11280 | 1 | reduced | 4 | 2 | True | 0.23877453467243479 | 294.2 | 298.1 | 6.6 | 84585afbeaf8bceb | True |
| A3 | arrivals | F4 | done | 696.81 | 678.16 | 18.65 | 33746 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.85546875 | 12768 | 1 | reduced | 4 | 2 | True | 0.18382386575485565 | 331.9 | 339.1 | 6.6 | 84585afbeaf8bceb | True |
| A3 | status | F1 | done | 532.18 | 448.81 | 83.37 | 33990 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.8515625 | 8352 | 1 | reduced | 4 | 2 | True | 0.17187877983214547 | 217.8 | 223.7 | 6.8 | 84585afbeaf8bceb | True |
| A3 | status | F2 | done | 538.89 | 458.49 | 80.4 | 33990 | 3 | 4 | 3 | epoch_cap | 16 | 4.8515625 | 8568 | 0 | reduced | 4 | 2 | False | 0.15268270178851515 | 254.9 | 196.6 | 6.6 | 84585afbeaf8bceb | True |
| A3 | status | F3 | done | 683.79 | 599.66 | 84.13 | 33990 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.8515625 | 11280 | 0 | reduced | 4 | 2 | True | 0.1600280432426312 | 293.0 | 299.3 | 6.8 | 84585afbeaf8bceb | True |
| A3 | status | F4 | done | 763.62 | 679.82 | 83.8 | 33990 | 4 | 4 | 4 | epoch_cap_still_improving | 16 | 4.853515625 | 12768 | 3 | reduced | 4 | 2 | True | 0.16009858522999157 | 331.8 | 340.7 | 6.9 | 84585afbeaf8bceb | True |


## Registered comparisons

| candidate | comparator | task | horizon | verdict | mae_rel | rmse_rel | macro_f1_rel | folds_pos | p_holm | accepted |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | B02 | departures | 1 | A better | 0.21302711797945786 | 0.27252467001343333 | nan | 4 | 0.004 | True |
| A1 | B02 | departures | 2 | A better | 0.21978609736380533 | 0.2844163482520153 | nan | 4 | 0.004 | True |
| A1 | B02 | departures | 4 | A better | 0.24173928466359934 | 0.31040333557761807 | nan | 4 | 0.004 | True |
| A1 | B02 | departures | 12 | A better | 0.3453108827040571 | 0.399991922024557 | nan | 4 | 0.004 | True |
| A1 | B05 | departures | 1 | A better | 0.07820543924491649 | 0.17233950366480127 | nan | 4 | 0.004 | True |
| A1 | B05 | departures | 2 | A better | 0.06084361694720206 | 0.15596635886109908 | nan | 4 | 0.004 | True |
| A1 | B05 | departures | 4 | A better | 0.0472772892641874 | 0.14167621485858528 | nan | 4 | 0.004 | True |
| A1 | B05 | departures | 12 | A better | 0.024929238848696883 | 0.11568492498362151 | nan | 4 | 0.004 | True |
| A1 | B06 | departures | 1 | A better | 0.05577226731663661 | 0.05789237890631359 | nan | 4 | 0.004 | True |
| A1 | B06 | departures | 2 | A better | 0.05783559598118264 | 0.06157201304479254 | nan | 4 | 0.004 | True |
| A1 | B06 | departures | 4 | A better | 0.06345318431157745 | 0.06908422773637297 | nan | 4 | 0.004 | True |
| A1 | B06 | departures | 12 | A better | 0.06712640109470636 | 0.07663414905582791 | nan | 4 | 0.004 | True |
| A1 | B09 | departures | 1 | A better | 0.02205173731042167 | 0.013976714230246119 | nan | 4 | 0.004 | True |
| A1 | B09 | departures | 2 | A better | 0.022924507947285355 | 0.017117973407981487 | nan | 4 | 0.004 | True |
| A1 | B09 | departures | 4 | A better | 0.022910949262038866 | 0.021694818707454905 | nan | 4 | 0.004 | True |
| A1 | B09 | departures | 12 | A better | 0.03345270649861464 | 0.035460093346095053 | nan | 4 | 0.004 | True |
| A1 | BLEND | departures | 1 | mixed (MAE and RMSE disagree): no claim | 0.008590897547439011 | 0.04830607246856381 | nan | 2 | 0.004 | False |
| A1 | BLEND | departures | 2 | mixed (MAE and RMSE disagree): no claim | 0.0030384084579172846 | 0.043575567090725416 | nan | 2 | 0.15000000000000013 | False |
| A1 | BLEND | departures | 4 | mixed (MAE and RMSE disagree): no claim | -0.0004933175129216528 | 0.042297412886114855 | nan | 2 | 0.8489999999999999 | False |
| A1 | BLEND | departures | 12 | mixed (MAE and RMSE disagree): no claim | -0.004165635567508419 | 0.03883538145800434 | nan | 2 | 0.08700000000000008 | False |
| A2 | B02 | departures | 1 | A better | 0.21338780329878448 | 0.2692089207747537 | nan | 4 | 0.004 | True |
| A2 | B02 | departures | 2 | A better | 0.221171638119524 | 0.28260387150230887 | nan | 4 | 0.004 | True |
| A2 | B02 | departures | 4 | A better | 0.24245853605969284 | 0.30901890752859695 | nan | 4 | 0.004 | True |
| A2 | B02 | departures | 12 | A better | 0.34482380042263044 | 0.3990353646656782 | nan | 4 | 0.004 | True |
| A2 | B05 | departures | 1 | A better | 0.07862791602028626 | 0.16856712191178802 | nan | 4 | 0.004 | True |
| A2 | B05 | departures | 2 | A better | 0.06251141527829605 | 0.15382853563554408 | nan | 4 | 0.004 | True |
| A2 | B05 | departures | 4 | A better | 0.048180998405287646 | 0.13995305176253542 | nan | 4 | 0.004 | True |
| A2 | B05 | departures | 12 | A better | 0.02420379576686352 | 0.11427511381003091 | nan | 4 | 0.004 | True |
| A2 | B06 | departures | 1 | A better | 0.056205025660743146 | 0.0535983602659106 | nan | 4 | 0.004 | True |
| A2 | B06 | departures | 2 | A better | 0.05950873609820021 | 0.05919510168932025 | nan | 4 | 0.004 | True |
| A2 | B06 | departures | 4 | A better | 0.06434154973928126 | 0.06721532962115744 | nan | 4 | 0.004 | True |
| A2 | B06 | departures | 12 | A better | 0.06643235228767232 | 0.07516208154193987 | nan | 4 | 0.004 | True |
| A2 | B09 | departures | 1 | mixed (MAE and RMSE disagree): no claim | 0.02249995044390027 | 0.009482533019768797 | nan | 3 | 0.004 | False |
| A2 | B09 | departures | 2 | A better | 0.024659644825875633 | 0.014628465973664418 | nan | 4 | 0.004 | True |
| A2 | B09 | departures | 4 | A better | 0.02383777119760382 | 0.01973078204173445 | nan | 4 | 0.004 | True |
| A2 | B09 | departures | 12 | A better | 0.03273360479310618 | 0.03392238447264911 | nan | 4 | 0.004 | True |
| A2 | BLEND | departures | 1 | mixed (MAE and RMSE disagree): no claim | 0.009045280051424827 | 0.043968360541306255 | nan | 3 | 0.004 | False |
| A2 | BLEND | departures | 2 | mixed (MAE and RMSE disagree): no claim | 0.004808860012677391 | 0.04115307316808656 | nan | 3 | 0.009000000000000005 | False |
| A2 | BLEND | departures | 4 | mixed (MAE and RMSE disagree): no claim | 0.0004557046384951355 | 0.040374737802802034 | nan | 2 | 0.743 | False |
| A2 | BLEND | departures | 12 | mixed (MAE and RMSE disagree): no claim | -0.004912724950515992 | 0.03730305360658176 | nan | 1 | 0.009000000000000005 | False |
| A3 | B02 | departures | 1 | A better | 0.21240493948773817 | 0.27193743486483424 | nan | 4 | 0.004 | True |
| A3 | B02 | departures | 2 | A better | 0.21863682027864176 | 0.28377174559941026 | nan | 4 | 0.004 | True |
| A3 | B02 | departures | 4 | A better | 0.2401432557973822 | 0.30999737338318206 | nan | 4 | 0.004 | True |
| A3 | B02 | departures | 12 | A better | 0.34109233463258476 | 0.400154842476007 | nan | 4 | 0.004 | True |
| A3 | B05 | departures | 1 | A better | 0.07747667112267381 | 0.1716713967001789 | nan | 4 | 0.004 | True |
| A3 | B05 | departures | 2 | A better | 0.0594602131052803 | 0.15520604757864181 | nan | 4 | 0.004 | True |
| A3 | B05 | departures | 4 | A better | 0.045271946092531185 | 0.14117092383075747 | nan | 4 | 0.004 | True |
| A3 | B05 | departures | 12 | A better | 0.01864628290772552 | 0.11592504343624611 | nan | 3 | 0.02100000000000002 | True |
| A3 | B06 | departures | 1 | A better | 0.055025763593341215 | 0.05713188753833895 | nan | 4 | 0.004 | True |
| A3 | B06 | departures | 2 | A better | 0.05644776123953421 | 0.060726670689370606 | nan | 4 | 0.004 | True |
| A3 | B06 | departures | 4 | A better | 0.061481889053666944 | 0.06853620215962548 | nan | 4 | 0.004 | True |
| A3 | B06 | departures | 12 | A better | 0.06111534635494901 | 0.07688487098243423 | nan | 4 | 0.004 | True |
| A3 | B09 | departures | 1 | A better | 0.02127857423331805 | 0.013180773107745295 | nan | 4 | 0.004 | True |
| A3 | B09 | departures | 2 | A better | 0.02148524818826679 | 0.01623258654930839 | nan | 4 | 0.004 | True |
| A3 | B09 | departures | 4 | A better | 0.020854318477532708 | 0.021118895216644097 | nan | 4 | 0.004 | True |
| A3 | B09 | departures | 12 | A better | 0.027224672286242237 | 0.0357219952817554 | nan | 4 | 0.004 | True |
| A3 | BLEND | departures | 1 | mixed (MAE and RMSE disagree): no claim | 0.007807092369225746 | 0.04753784280919503 | nan | 3 | 0.027000000000000024 | False |
| A3 | BLEND | departures | 2 | mixed (MAE and RMSE disagree): no claim | 0.001569855913446946 | 0.04271401341357873 | nan | 3 | 0.8259999999999998 | False |
| A3 | BLEND | departures | 4 | mixed (MAE and RMSE disagree): no claim | -0.0025992108856246845 | 0.041733618042055616 | nan | 2 | 0.8259999999999998 | False |
| A3 | BLEND | departures | 12 | mixed (MAE and RMSE disagree): no claim | -0.010636066942415747 | 0.0390963669002321 | nan | 2 | 0.004 | False |
| A2 | A1 | departures | 1 | inconclusive | 0.0004583198831458765 | -0.00455788547323086 | nan | 0 | 1.0 | False |
| A2 | A1 | departures | 2 | inconclusive | 0.0017758473042292458 | -0.0025328649491628457 | nan | 0 | 0.20400000000000018 | False |
| A2 | A1 | departures | 4 | inconclusive | 0.000948554213011554 | -0.0020075909882492386 | nan | 1 | 1.0 | False |
| A2 | A1 | departures | 12 | inconclusive | -0.0007439901910060413 | -0.001594240801067973 | nan | 1 | 1.0 | False |
| A3 | A1 | departures | 1 | inconclusive | -0.0007905971170471168 | -0.0008072234540378637 | nan | 2 | 1.0 | False |
| A3 | A1 | departures | 2 | inconclusive | -0.0014730282058296822 | -0.0009008068463140242 | nan | 2 | 1.0 | False |
| A3 | A1 | departures | 4 | inconclusive | -0.0021048550108640116 | -0.0005886951248176889 | nan | 2 | 1.0 | False |
| A3 | A1 | departures | 12 | inconclusive | -0.006443589728352472 | 0.00027153043005645445 | nan | 2 | 1.0 | False |
| A3 | A2 | departures | 1 | inconclusive | -0.0012494896661507755 | 0.003733644495186179 | nan | 2 | 1.0 | False |
| A3 | A2 | departures | 2 | inconclusive | -0.003254655280865649 | 0.0016279347639456996 | nan | 2 | 1.0 | False |
| A3 | A2 | departures | 4 | inconclusive | -0.0030563082979878846 | 0.0014160530081734576 | nan | 2 | 1.0 | False |
| A3 | A2 | departures | 12 | inconclusive | -0.005695362243702889 | 0.0018628014770054955 | nan | 2 | 1.0 | False |
| A1 | B02 | arrivals | 1 | A better | 0.19477800781402207 | 0.26490329644499533 | nan | 4 | 0.004 | True |
| A1 | B02 | arrivals | 2 | A better | 0.208988810173552 | 0.2841245352794517 | nan | 4 | 0.004 | True |
| A1 | B02 | arrivals | 4 | A better | 0.23544061551994988 | 0.3152103881104914 | nan | 4 | 0.004 | True |
| A1 | B02 | arrivals | 12 | A better | 0.34295648983354493 | 0.4092070919373359 | nan | 4 | 0.004 | True |
| A1 | B05 | arrivals | 1 | A better | 0.06337045686974906 | 0.1689590475433062 | nan | 4 | 0.004 | True |
| A1 | B05 | arrivals | 2 | A better | 0.05063645305358734 | 0.15597363639559553 | nan | 4 | 0.004 | True |
| A1 | B05 | arrivals | 4 | A better | 0.038349943300783895 | 0.14283868883316847 | nan | 4 | 0.004 | True |
| A1 | B05 | arrivals | 12 | A better | 0.01635978835915212 | 0.11777559830398676 | nan | 3 | 0.015000000000000013 | True |
| A1 | B06 | arrivals | 1 | A better | 0.04205140497970744 | 0.05803570389627473 | nan | 4 | 0.004 | True |
| A1 | B06 | arrivals | 2 | A better | 0.04774065995986069 | 0.06482303284127318 | nan | 4 | 0.004 | True |
| A1 | B06 | arrivals | 4 | A better | 0.05477813581519642 | 0.07451913807305921 | nan | 4 | 0.004 | True |
| A1 | B06 | arrivals | 12 | A better | 0.05899635070197603 | 0.08506142264341171 | nan | 4 | 0.004 | True |
| A1 | B09 | arrivals | 1 | A better | 0.02444853812692001 | 0.021878661499384 | nan | 3 | 0.004 | True |
| A1 | B09 | arrivals | 2 | A better | 0.027669525677341822 | 0.026080266653436057 | nan | 4 | 0.004 | True |
| A1 | B09 | arrivals | 4 | A better | 0.025938345283106838 | 0.031072794621359468 | nan | 4 | 0.004 | True |
| A1 | B09 | arrivals | 12 | A better | 0.036065552760394255 | 0.04221142295706107 | nan | 4 | 0.004 | True |
| A1 | BLEND | arrivals | 1 | mixed (MAE and RMSE disagree): no claim | 0.0016745174507659592 | 0.04890343466200296 | nan | 2 | 0.7819999999999998 | False |
| A1 | BLEND | arrivals | 2 | mixed (MAE and RMSE disagree): no claim | -0.0016672258751256246 | 0.04527604291446739 | nan | 2 | 0.7819999999999998 | False |
| A1 | BLEND | arrivals | 4 | mixed (MAE and RMSE disagree): no claim | -0.005009501072812543 | 0.0455782400062708 | nan | 2 | 0.051000000000000045 | False |
| A1 | BLEND | arrivals | 12 | mixed (MAE and RMSE disagree): no claim | -0.010421154437876905 | 0.039306114167631655 | nan | 1 | 0.004 | False |
| A2 | B02 | arrivals | 1 | A better | 0.19830032876488526 | 0.25920229991586907 | nan | 4 | 0.004 | True |
| A2 | B02 | arrivals | 2 | A better | 0.2152656733026844 | 0.27975188910605897 | nan | 4 | 0.004 | True |
| A2 | B02 | arrivals | 4 | A better | 0.2417814694713501 | 0.31199312767811843 | nan | 4 | 0.004 | True |
| A2 | B02 | arrivals | 12 | A better | 0.348708472040057 | 0.40631013065534777 | nan | 4 | 0.004 | True |
| A2 | B05 | arrivals | 1 | A better | 0.0674676001358052 | 0.16251396138987215 | nan | 4 | 0.004 | True |
| A2 | B05 | arrivals | 2 | A better | 0.05816988003997137 | 0.15081823041936462 | nan | 4 | 0.004 | True |
| A2 | B05 | arrivals | 4 | A better | 0.04632536376603956 | 0.13881159624487882 | nan | 4 | 0.004 | True |
| A2 | B05 | arrivals | 12 | A better | 0.02497090909533372 | 0.11344959861973296 | nan | 3 | 0.004 | True |
| A2 | B06 | arrivals | 1 | A better | 0.046241805190871337 | 0.05073035868566822 | nan | 4 | 0.004 | True |
| A2 | B06 | arrivals | 2 | A better | 0.05529706575758567 | 0.059110868940687594 | nan | 4 | 0.004 | True |
| A2 | B06 | arrivals | 4 | A better | 0.06261730948061689 | 0.07017106837939042 | nan | 4 | 0.004 | True |
| A2 | B06 | arrivals | 12 | A better | 0.06723421647992718 | 0.08057500854157186 | nan | 4 | 0.004 | True |
| A2 | B09 | arrivals | 1 | A better | 0.028715939397807203 | 0.01429290260686153 | nan | 3 | 0.004 | True |
| A2 | B09 | arrivals | 2 | A better | 0.03538520072986135 | 0.020131457670477068 | nan | 4 | 0.004 | True |
| A2 | B09 | arrivals | 4 | A better | 0.034016701023151 | 0.026520606466645755 | nan | 4 | 0.004 | True |
| A2 | B09 | arrivals | 12 | A better | 0.0445041625373352 | 0.03751489328285996 | nan | 4 | 0.004 | True |
| A2 | BLEND | arrivals | 1 | mixed (MAE and RMSE disagree): no claim | 0.006041540206090305 | 0.041527264708262866 | nan | 2 | 0.004 | False |
| A2 | BLEND | arrivals | 2 | mixed (MAE and RMSE disagree): no claim | 0.006281243323060292 | 0.03944448384682135 | nan | 3 | 0.004 | False |
| A2 | BLEND | arrivals | 4 | mixed (MAE and RMSE disagree): no claim | 0.0033255198496055295 | 0.04109420095119377 | nan | 2 | 0.3059999999999998 | False |
| A2 | BLEND | arrivals | 12 | mixed (MAE and RMSE disagree): no claim | -0.0015755842260386616 | 0.034595338271175106 | nan | 2 | 0.45899999999999996 | False |
| A3 | B02 | arrivals | 1 | A better | 0.19853674764839147 | 0.2644200614545202 | nan | 4 | 0.004 | True |
| A3 | B02 | arrivals | 2 | A better | 0.21318071070566488 | 0.2841016514689445 | nan | 4 | 0.004 | True |
| A3 | B02 | arrivals | 4 | A better | 0.24042444971244484 | 0.3156279213910477 | nan | 4 | 0.004 | True |
| A3 | B02 | arrivals | 12 | A better | 0.34609285550557317 | 0.41012768330733423 | nan | 4 | 0.004 | True |
| A3 | B05 | arrivals | 1 | A better | 0.06774260120755267 | 0.16841274109844973 | nan | 4 | 0.004 | True |
| A3 | B05 | arrivals | 2 | A better | 0.05566752923657586 | 0.15594665608921596 | nan | 4 | 0.004 | True |
| A3 | B05 | arrivals | 4 | A better | 0.044618526920422036 | 0.14336132143156602 | nan | 4 | 0.004 | True |
| A3 | B05 | arrivals | 12 | A better | 0.021055147716153275 | 0.11915030703782478 | nan | 3 | 0.005000000000000004 | True |
| A3 | B06 | arrivals | 1 | A better | 0.046523065687341617 | 0.05741647909842941 | nan | 4 | 0.004 | True |
| A3 | B06 | arrivals | 2 | A better | 0.05278708216673181 | 0.06479313879746 | nan | 4 | 0.004 | True |
| A3 | B06 | arrivals | 4 | A better | 0.06093963110495957 | 0.07508342680300395 | nan | 4 | 0.004 | True |
| A3 | B06 | arrivals | 12 | A better | 0.06348818647425834 | 0.08648710759476815 | nan | 4 | 0.004 | True |
| A3 | B09 | arrivals | 1 | A better | 0.02900236822073681 | 0.021235667926690727 | nan | 4 | 0.004 | True |
| A3 | B09 | arrivals | 2 | A better | 0.03282231325497017 | 0.026049134151031047 | nan | 4 | 0.004 | True |
| A3 | B09 | arrivals | 4 | A better | 0.032287834778520826 | 0.0316635736689063 | nan | 4 | 0.004 | True |
| A3 | B09 | arrivals | 12 | A better | 0.04066684759647278 | 0.04370387807335575 | nan | 4 | 0.004 | True |
| A3 | BLEND | arrivals | 1 | mixed (MAE and RMSE disagree): no claim | 0.0063346556428896935 | 0.0482782065287936 | nan | 3 | 0.03600000000000003 | False |
| A3 | BLEND | arrivals | 2 | mixed (MAE and RMSE disagree): no claim | 0.003641029470879339 | 0.045245524027877064 | nan | 2 | 0.18200000000000016 | False |
| A3 | BLEND | arrivals | 4 | mixed (MAE and RMSE disagree): no claim | 0.0015417241386015863 | 0.046160174722518876 | nan | 2 | 0.499 | False |
| A3 | BLEND | arrivals | 12 | mixed (MAE and RMSE disagree): no claim | -0.005597957535335007 | 0.04080309642391435 | nan | 2 | 0.12300000000000011 | False |
| A2 | A1 | arrivals | 1 | inconclusive | 0.004374347676844941 | -0.007755437484014866 | nan | 1 | 0.009000000000000005 | False |
| A2 | A1 | arrivals | 2 | inconclusive | 0.007935239361796614 | -0.00610811012373454 | nan | 1 | 0.004 | False |
| A2 | A1 | arrivals | 4 | inconclusive | 0.008293474751751828 | -0.004698173536096341 | nan | 1 | 0.010000000000000007 | False |
| A2 | A1 | arrivals | 12 | inconclusive | 0.008754339883906389 | -0.004903513976645143 | nan | 1 | 0.05700000000000005 | False |
| A3 | A1 | arrivals | 1 | inconclusive | 0.004667954763835163 | -0.0006573760814572652 | nan | 2 | 1.0 | False |
| A3 | A1 | arrivals | 2 | inconclusive | 0.005299420015831411 | -3.196618914172227e-05 | nan | 2 | 1.0 | False |
| A3 | A1 | arrivals | 4 | inconclusive | 0.0065185704258725165 | 0.0006097249042728246 | nan | 2 | 1.0 | False |
| A3 | A1 | arrivals | 12 | inconclusive | 0.0047734520218207085 | 0.0015582302316680967 | nan | 2 | 0.7719999999999998 | False |
| A3 | A2 | arrivals | 1 | inconclusive | 0.0002948970693002237 | 0.007043436471331558 | nan | 2 | 0.942 | False |
| A3 | A2 | arrivals | 2 | inconclusive | -0.0026569025032897636 | 0.006039255496952065 | nan | 2 | 0.8919999999999999 | False |
| A3 | A2 | arrivals | 4 | inconclusive | -0.0017897475520139486 | 0.005283077624882798 | nan | 2 | 0.942 | False |
| A3 | A2 | arrivals | 12 | inconclusive | -0.004016045691054469 | 0.006430213566218474 | nan | 2 | 0.8919999999999999 | False |
| A1 | B02 | status | 1 | inconclusive | nan | nan | 0.0073463627249342285 | 4 | 0.004 | False |
| A1 | B02 | status | 2 | inconclusive | nan | nan | 0.0007182366855398695 | 2 | 1.0 | False |
| A1 | B02 | status | 4 | inconclusive | nan | nan | -0.00568721122808679 | 1 | 0.27300000000000024 | False |
| A1 | B02 | status | 12 | inconclusive | nan | nan | 0.00042079689461268377 | 2 | 1.0 | False |
| A1 | B06 | status | 1 | inconclusive | nan | nan | 0.009384314934144747 | 4 | 0.004 | False |
| A1 | B06 | status | 2 | inconclusive | nan | nan | 0.00908680217087812 | 3 | 0.004 | False |
| A1 | B06 | status | 4 | A better | nan | nan | 0.03887256354079561 | 4 | 0.004 | True |
| A1 | B06 | status | 12 | A better | nan | nan | 0.11713665676504986 | 4 | 0.004 | True |
| A1 | B09 | status | 1 | inconclusive | nan | nan | -0.005602999985899488 | 0 | 0.004 | False |
| A1 | B09 | status | 2 | inconclusive | nan | nan | 0.0010094022974768573 | 1 | 0.08300000000000007 | False |
| A1 | B09 | status | 4 | inconclusive | nan | nan | 0.004738980865493463 | 1 | 0.004 | False |
| A1 | B09 | status | 12 | A better | nan | nan | 0.0278201780241087 | 3 | 0.004 | True |
| A2 | B02 | status | 1 | inconclusive | nan | nan | 0.003926780517755117 | 1 | 0.4289999999999997 | False |
| A2 | B02 | status | 2 | inconclusive | nan | nan | -0.000997820164844084 | 1 | 1.0 | False |
| A2 | B02 | status | 4 | inconclusive | nan | nan | -0.007199030736925404 | 1 | 0.2280000000000002 | False |
| A2 | B02 | status | 12 | inconclusive | nan | nan | 0.0012901768839418157 | 2 | 1.0 | False |
| A2 | B06 | status | 1 | inconclusive | nan | nan | 0.00595781460488611 | 3 | 0.004 | False |
| A2 | B06 | status | 2 | inconclusive | nan | nan | 0.007356394693511924 | 2 | 0.004 | False |
| A2 | B06 | status | 4 | A better | nan | nan | 0.03729299237718017 | 4 | 0.004 | True |
| A2 | B06 | status | 12 | A better | nan | nan | 0.1181074645069044 | 4 | 0.004 | True |
| A2 | B09 | status | 1 | inconclusive | nan | nan | -0.008978623717663559 | 0 | 0.004 | False |
| A2 | B09 | status | 2 | inconclusive | nan | nan | -0.0007071538510358238 | 1 | 0.5669999999999998 | False |
| A2 | B09 | status | 4 | inconclusive | nan | nan | 0.0032113086785157674 | 1 | 0.1260000000000001 | False |
| A2 | B09 | status | 12 | A better | nan | nan | 0.028713368467746584 | 2 | 0.004 | False |
| A3 | B02 | status | 1 | inconclusive | nan | nan | -0.0027009658093437136 | 1 | 0.44199999999999995 | False |
| A3 | B02 | status | 2 | inconclusive | nan | nan | -0.007267572489211169 | 1 | 0.004 | False |
| A3 | B02 | status | 4 | B better | nan | nan | -0.011392743484097655 | 1 | 0.004 | False |
| A3 | B02 | status | 12 | inconclusive | nan | nan | -0.0035178254841360004 | 2 | 0.6789999999999999 | False |
| A3 | B06 | status | 1 | inconclusive | nan | nan | -0.0006833402485837903 | 1 | 0.9259999999999999 | False |
| A3 | B06 | status | 2 | inconclusive | nan | nan | 0.001034211194234808 | 2 | 0.9259999999999999 | False |
| A3 | B06 | status | 4 | A better | nan | nan | 0.03291133988150063 | 4 | 0.004 | True |
| A3 | B06 | status | 12 | A better | nan | nan | 0.112738528047501 | 4 | 0.004 | True |
| A3 | B09 | status | 1 | B better | nan | nan | -0.01552117085774906 | 0 | 0.004 | False |
| A3 | B09 | status | 2 | inconclusive | nan | nan | -0.006978730401449057 | 1 | 0.004 | False |
| A3 | B09 | status | 4 | inconclusive | nan | nan | -0.0010263786158825317 | 1 | 0.477 | False |
| A3 | B09 | status | 12 | A better | nan | nan | 0.023773685221219015 | 3 | 0.004 | False |
| A2 | A1 | status | 1 | inconclusive | nan | nan | -0.0033946439216089785 | 0 | 0.004 | False |
| A2 | A1 | status | 2 | inconclusive | nan | nan | -0.0017148252000160139 | 2 | 0.004 | False |
| A2 | A1 | status | 4 | inconclusive | nan | nan | -0.0015204667242647847 | 2 | 0.2899999999999998 | False |
| A2 | A1 | status | 12 | inconclusive | nan | nan | 0.0008690143108057709 | 3 | 0.6190000000000001 | False |
| A3 | A1 | status | 1 | inconclusive | nan | nan | -0.009974055504701776 | 1 | 0.004 | False |
| A3 | A1 | status | 2 | inconclusive | nan | nan | -0.00798007759027225 | 1 | 0.004 | False |
| A3 | A1 | status | 4 | inconclusive | nan | nan | -0.005738166420506199 | 1 | 0.004 | False |
| A3 | A1 | status | 12 | inconclusive | nan | nan | -0.003936965715801278 | 2 | 0.30100000000000005 | False |
| A3 | A2 | status | 1 | inconclusive | nan | nan | -0.006601822419440493 | 1 | 0.004 | False |
| A3 | A2 | status | 2 | inconclusive | nan | nan | -0.006276014658348041 | 2 | 0.004 | False |
| A3 | A2 | status | 4 | inconclusive | nan | nan | -0.004224122333689012 | 2 | 0.030000000000000027 | False |
| A3 | A2 | status | 12 | inconclusive | nan | nan | -0.004801807187443431 | 3 | 0.21499999999999997 | False |


Acceptance: Holm across horizons within candidate x comparator x task; >= 3/4 folds favourable; flows MAE AND RMSE >= 1% with CI above 0; status macro-F1 >= 1% with no log-loss / Brier deterioration. Negative and inconclusive results are kept.


## Convergence and the 4-epoch cap

| model | task | fold | best_epoch | epochs_inner | epochs_refit | epoch_cap | stop_reason | cap_reached_still_improving | best_holdout_loss | seconds | key_identity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | arrivals | F1 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.22382666383592076 | 711.69 | True |
| A1 | arrivals | F2 | 1 | 3 | 1 | 4 | early_stop_patience | False | 0.31909817555492176 | 483.03 | True |
| A1 | arrivals | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.2368391064372034 | 1080.27 | True |
| A1 | arrivals | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.18243545467855707 | 1215.62 | True |
| A1 | departures | F1 | 1 | 3 | 1 | 4 | early_stop_patience | False | 0.23536467651407494 | 423.03 | True |
| A1 | departures | F2 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.32685942013430325 | 949.94 | True |
| A1 | departures | F3 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.2408616103610096 | 949.99 | True |
| A1 | departures | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.19189495005602586 | 1217.69 | True |
| A1 | status | F1 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.16272002672635383 | 781.14 | True |
| A1 | status | F2 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.14433892102409926 | 1010.73 | True |
| A1 | status | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.15249595512319825 | 1143.94 | True |
| A1 | status | F4 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.15413730249533125 | 1137.41 | True |
| A2 | arrivals | F1 | 1 | 3 | 1 | 4 | early_stop_patience | False | 0.22637693065869846 | 429.3 | True |
| A2 | arrivals | F2 | 1 | 3 | 1 | 4 | early_stop_patience | False | 0.31917517116786853 | 498.14 | True |
| A2 | arrivals | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.23707451421353176 | 1114.9 | True |
| A2 | arrivals | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.1809708992784504 | 1248.72 | True |
| A2 | departures | F1 | 1 | 3 | 1 | 4 | early_stop_patience | False | 0.23749680751226848 | 428.75 | True |
| A2 | departures | F2 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.32758571802352543 | 972.37 | True |
| A2 | departures | F3 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.24064730385945166 | 972.19 | True |
| A2 | departures | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.19284000997530198 | 1247.85 | True |
| A2 | status | F1 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.16111204807615132 | 795.88 | True |
| A2 | status | F2 | 2 | 4 | 2 | 4 | patience_exhausted_at_cap | False | 0.1445191555152323 | 793.09 | True |
| A2 | status | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.15223287799613994 | 1170.42 | True |
| A2 | status | F4 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.15407153586786287 | 1156.57 | True |
| A3 | arrivals | F1 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.22769424796745155 | 408.77 | True |
| A3 | arrivals | F2 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.3198605102376634 | 542.51 | True |
| A3 | arrivals | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.23877453467243479 | 617.94 | True |
| A3 | arrivals | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.18382386575485565 | 696.81 | True |
| A3 | departures | F1 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.24066839147727953 | 416.78 | True |
| A3 | departures | F2 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.3316706085979806 | 549.91 | True |
| A3 | departures | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.24370185991020682 | 626.25 | True |
| A3 | departures | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.1946066911766954 | 694.75 | True |
| A3 | status | F1 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.17187877983214547 | 532.18 | True |
| A3 | status | F2 | 3 | 4 | 3 | 4 | epoch_cap | False | 0.15268270178851515 | 538.89 | True |
| A3 | status | F3 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.1600280432426312 | 683.79 | True |
| A3 | status | F4 | 4 | 4 | 4 | 4 | epoch_cap_still_improving | True | 0.16009858522999157 | 763.62 | True |


stop_reason = epoch_cap_still_improving: the best inner-holdout epoch was the last allowed epoch (training truncated by the approved cap; the model may be under-trained and its result is a lower bound for that architecture at this budget). Learning curves: report/learning_curves.csv and figures/learning_curves. No epoch extension or selection on outer outcomes.


## Paired uncertainty

Registered decision: pooled C2 rule above. report/uncertainty.csv adds per-fold paired intervals (each fold alone) and pooled block-length sensitivity (flows 3/7/14 days, status 1/3/7 days) of the relative primary-metric gain (95% percentile, B = 1000); descriptive only.

Block-length sensitivity: 313/336 candidate x comparator x task x horizon x metric cells keep the same interval sign across block lengths. Per-fold: median 4.0 of 4 folds with a 95% interval above zero.


## Limitations (stated before results)

- Single seed (0): no seed-variance estimate; between-architecture differences smaller than seed variation cannot be excluded.
- Reduced capacity (A1 36k, A2 36k, A3 34k parameters) and a 4-epoch cap chosen for budget, not accuracy; capacities match
  within C5 but differ from B09 in capacity and inputs. Results concern these configurations, not the architecture families.
- Development folds only (F1-F4 outer months); no official validation/test; C5 is exploratory, C6 confirms.
- Block bootstrap over days within fold months; folds are four consecutive months, so cross-season generalisation is limited.
- Community-, event- and station-level heterogeneity diagnostics of C2 are not part of this report (C3 day statistics only for the
  full population; disruption subgroups are reported as point metrics without paired intervals).
- Corruption robustness was not run (off); the implemented scenario covers only network-wide flow gaps of 1 h / 3 h before the
  origin, not all C2 scenarios, and daily anchors that fall inside the 96-bin window are not masked by it.
- The fixed B05/B09 blend and C3 baselines were not retrained; comparisons require verified identical keys, targets and masks.


## Figures
- report/figures/learning_curves
- report/figures/gain_heatmap_departures
- report/figures/gain_heatmap_arrivals
- report/figures/gain_heatmap_status
- report/figures/accuracy_compute_tradeoff


## Profiling

# UM-C5 profiling report (no architecture ranking)

Profiling wall clock 1.2 min (limit 30.0 min). Device cuda; 1200 stations; F4 boundary; effective batch 16 origins; real Poisson / CE losses; fp16 autocast with fp32 losses.

Budget: cap 12.0 GPU-h; already spent 0.03 h (setup, checks, profiling, earlier sessions; ledger.json); report reserve 0.25 h. A capacity fits only if it is completely profiled (9/9 units, 36 job estimates) and spent + schedule (upper x margin) + reserve <= cap.

## Units

| model | task | capacity | n_params | micro_batch | step_seconds | steps_measured | holdout_seconds_per_origin | predict_seconds_per_origin | finite_train_loss | finite_holdout_loss | finite_predictions | amp_skipped | unit_seconds | peak_alloc_gb | peak_reserved_gb | status | attempt | device | n_stations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | departures | standard | 62657 | 16 | 0.113 | 12 | 0.0032 | 0.0032 | True | True | True | 0 | 9.8 | 11.1315 | 20.5273 | ok | 0 | cuda | 1200 |
| A1 | arrivals | standard | 62657 | 16 | 0.1131 | 12 | 0.0032 | 0.0032 | True | True | True | 0 | 4.1 | 11.1315 | 20.5273 | ok | 0 | cuda | 1200 |
| A1 | status | standard | 62851 | 16 | 0.1132 | 12 | 0.0032 | 0.0033 | True | True | True | 0 | 4.1 | 11.135 | 20.5254 | ok | 0 | cuda | 1200 |
| A2 | departures | standard | 62029 | 16 | 0.1248 | 12 | 0.0048 | 0.0048 | True | True | True | 0 | 5.0 | 4.44 | 5.875 | ok | 0 | cuda | 1200 |
| A2 | arrivals | standard | 62029 | 16 | 0.1248 | 12 | 0.0048 | 0.0048 | True | True | True | 0 | 5.0 | 4.44 | 5.875 | ok | 0 | cuda | 1200 |
| A2 | status | standard | 62175 | 16 | 0.1252 | 12 | 0.0048 | 0.0048 | True | True | True | 0 | 5.0 | 4.4423 | 5.8711 | ok | 0 | cuda | 1200 |
| A3 | departures | standard | 60082 | 16 | 0.0507 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.3 | 4.1685 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | arrivals | standard | 60082 | 16 | 0.0507 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.3 | 4.1685 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | status | standard | 60486 | 16 | 0.0509 | 12 | 0.0022 | 0.0023 | True | True | True | 0 | 2.3 | 4.1727 | 4.627 | ok | 0 | cuda | 1200 |
| A1 | departures | reduced | 36241 | 16 | 0.0899 | 12 | 0.0027 | 0.0028 | True | True | True | 0 | 3.3 | 7.3772 | 12.1523 | ok | 0 | cuda | 1200 |
| A1 | arrivals | reduced | 36241 | 16 | 0.0901 | 12 | 0.0028 | 0.0028 | True | True | True | 0 | 3.3 | 7.3772 | 12.1523 | ok | 0 | cuda | 1200 |
| A1 | status | reduced | 36387 | 16 | 0.0902 | 12 | 0.0028 | 0.0028 | True | True | True | 0 | 3.3 | 7.3813 | 12.1484 | ok | 0 | cuda | 1200 |
| A2 | departures | reduced | 35921 | 16 | 0.0921 | 12 | 0.0039 | 0.0039 | True | True | True | 0 | 4.0 | 4.1693 | 5.0508 | ok | 0 | cuda | 1200 |
| A2 | arrivals | reduced | 35921 | 16 | 0.0928 | 12 | 0.0039 | 0.0039 | True | True | True | 0 | 3.9 | 4.1693 | 5.0508 | ok | 0 | cuda | 1200 |
| A2 | status | reduced | 36019 | 16 | 0.0926 | 12 | 0.0039 | 0.004 | True | True | True | 0 | 4.0 | 4.1737 | 5.041 | ok | 0 | cuda | 1200 |
| A3 | departures | reduced | 33746 | 16 | 0.051 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.3 | 4.1683 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | arrivals | reduced | 33746 | 16 | 0.0502 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.2 | 4.1683 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | status | reduced | 33990 | 16 | 0.0505 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.2 | 4.1732 | 4.627 | ok | 0 | cuda | 1200 |



## Projected schedule (upper = 8 inner + 8 refit epochs, x margin; typical = 5 + 4 epochs)

                upper_margin_hours  typical_hours
capacity model                                   
reduced  A1                   8.25           3.77
         A2                   8.52           3.90
         A3                   4.74           2.20
standard A1                  10.30           4.70
         A2                  11.43           5.21
         A3                   4.76           2.20


OOF storage (float32): 3.17 GB per capacity setting.

## Capacity status

- standard: complete True (9/9 units, 36/36 job estimates); schedule upper 26.48 h vs remaining 11.72 h; fits False
- reduced: complete True (9/9 units, 36/36 job estimates); schedule upper 21.50 h vs remaining 11.72 h; fits False

**Recommendation:** NONE: no completely profiled capacity fits the cap (rerun profile to complete missing units, or request a budget decision); full training is blocked (decision by Amine after ChatGPT review; full training does not start automatically).
