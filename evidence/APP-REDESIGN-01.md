# APP-REDESIGN-01: the explorer replaces the Streamlit app (28 December 2026)

Application work only. No training, no test evaluation, no change to research code, checkpoints, results or replay assets. No Git commit:
this folder is not a repository. The previous app is archived in `outputs/previous_streamlit_app_20261228.zip` (SHA-256 `362fdde70bd7c6a0…`).

**Data.** `app/assets/replay.npz` SHA-256 `685b4a43936ec90d…`, F4 development week, 672 issue times, 4 leads, 1,200 stations, checked at
every start. Official scores are read from `results/UM-FINAL/c7/test/`.

## Observed problems and what changed (1440 × 900, Edge)

| Task | Previous app, measured | Explorer, measured |
|---|---|---|
| See the city on arrival | map began at y = 567 of 900; Play was off screen at y = 1188; page 1,504 px tall | map from y = 53, 1,020 × 554 px, all visible; Play on screen; page 900 px, no scrolling |
| Find a pattern | 1,200 equal dots in 12% of the map; 608 station centres (51%) hidden under other dots | 67 circles over 38% of the map, no centre hidden; nine named places |
| Know what time it is | map at issue 14:30 while the panel still said 12:00 | one window drives map, week and panel; at most 3.7 bins apart during the fastest playback, equal when paused |
| Go from city to station | another tab removed the map; zoom went from 14 back to 11 and Error back to Forecast | the map stays; position, zoom and selection survive play, seek and selection |
| Judge an error | no reference for "unusual"; none of the 20 silent stations shown | errors beyond counting noise in full colour; silent stations marked at every zoom |
| Not over-trust status | map colouring and rankings by empty/full probability | never on the map; shown once per station with the observed status and the test result |

## Checks on the finished version

| Check | Result |
|---|---|
| `python -m pytest tests/test_app_explorer.py` | 28 passed |
| `python -m pytest tests/test_app_replay.py` | 8 passed |
| `python scripts/audit_submission.py` | pass |
| Displayed numbers against `replay.npz`, read by separate code: 820 random views in Edge, the last 200 on the finished version | 9,170 values, 0 mismatches |
| Real mouse and keyboard: open, select, play at three speeds, seek, drag, Back, Escape, search | 33 of 33 |
| All stations reachable | 1,200 by search, 1,200 by a real click on the map |
| Unavailable observations, injected in a temporary copy because this week has none; server stopped under an open page | 10 of 10 |
| Street tiles blocked; windows of 420, 768, 1024 and 1280 px | 18 of 18 |
| Frame time while playing, city and station level | median 16.7 ms |
| Slow server, one lost request, server gone and back | 5 of 5 |
| `Open dashboard.cmd` | ready in 2.3 s; a second double-click reuses it in 0.9 s; missing data or Python environment explained |
| Server ended the way Windows did it, twice | the launcher had it back on the same address in 2 to 3 s |
| Artificial memory shortages: server process capped at 0.05 to 5 MB above its use, 40 requests each | 230 of 231 survived, 1 ended the program (the first version froze for good in 2 of 4) |
| Server memory | 69 MB (previous app: 485 MB) |

Verification found and fixed: a server that froze for good after a real memory shortage on this PC (Python's `Thread.start()`
waited for a thread that never came up; all threads now start before the first request), about 350 MB reserved by numpy on start,
a 22 s wait while the launcher asked ten closed ports, a possible crash when a silence starts after the last feed snapshot, a
status panel that loaded forever after the server closed, and status probabilities rounded twice.

## Limits

- One development week; 20 silent stations. The data do not say why a station went silent.
- The clear-miss rule compares with pure counting noise. Real demand varies more than that, so some highlighted misses are ordinary.
- This PC often runs out of memory: Windows logged 16 shortages on 28 December by midday. Edge can then fail to load the page; close
  other programs and reload.
- Checked by its author on one Windows PC in Edge. No one else has tried it yet.
