# Data

**There is no data in this repository**: raw trips, the processed dataset, full prediction arrays and the RASP-Net weights are excluded because of
their size and because the right to redistribute them has not been confirmed. This also means that there is no small sample and no download
script here. Sources, content and known biases are in the [data sheet](../DATASHEET.md).

| You want to | You need | How |
|---|---|---|
| Read the results | nothing | [Index of results](../results/README.md) |
| Open the application | `app_bundle.zip` (28.6 MB), from the project team | [Application guide](../app/README.md#install-it-once) |
| Train again or rebuild the application's forecasts | the processed dataset `urban_mobility_1200.zip`, from the project team | see below |
| Check the origin of the counts | the raw Citi Bike and CityBikes files | [Audit C0](../evidence/UM-C0-002.md), scripts in [`src/audit`](../src/audit/) |

## Sources

- Trips: [Citi Bike System Data](https://citibikenyc.com/system-data), 15 monthly archives, October 2024 to December 2025.
- Station status: [CityBikes](https://citybik.es), 14 monthly files of changes.
- Hourly weather, retrieved afterwards. It is not used by the final model.

## From the processed dataset to the training cache

1. Extract `urban_mobility_1200.zip` into a folder outside Git, for example `D:/data/UrbanMobility`. Add `validated_outages.csv` and
   `candidate_outages.csv` at the root of this folder. The first is in the ZIP under `evaluation_only/`; the second is a separate file.
2. Build the cache (about 1.2 GB, in `work/`, which Git ignores):

   ```sh
   python -m src.contract.build_cache --root "D:/data/UrbanMobility"
   ```

The program that turned the raw files into the processed dataset is not in this repository. What we checked is its output: the trip counts
rebuilt from the raw files are identical, and the choice of the 1,200 stations is reproduced exactly, although the original selection script
was not found ([audit C0](../evidence/UM-C0-002.md)).

## Rebuild the application's forecasts

`python -m app.prepare --source <FOLDER>` accepts two kinds of folder, described in the [application guide](../app/README.md#replay-data):

- `app_bundle.zip`, produced by [the export cell](../notebooks/UM-CLOSEOUT_drive_export_cell.py) and limited to one week of August 2025;
- the cache built above, with the frozen weights and the saved development predictions of the project Drive
  (`MyDrive/UM-C5/jobs/A3/<task>/F4_s0/` and `MyDrive/UM-C5/predictions/A3/`).

The project Drive is private.
