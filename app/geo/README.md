# Bundled geography

Used for orientation on the map and for grouping stations. None of it enters model training. Rebuild everything with
`python scripts/build_app_geography.py --download work/geo`.

| File | Source | Processing |
|---|---|---|
| `neighbourhoods.geojson` | NYC Department of City Planning, 2020 Neighborhood Tabulation Areas ([dataset 9nt8-h7nd](https://data.cityofnewyork.us/resource/9nt8-h7nd.geojson)), retrieved 2026-12-28 | all 262 areas, WGS 84, borders simplified at 8 m with shared borders kept shared, islets under 4,000 square metres dropped, short map labels added |
| `surroundings.geojson` | US Census Bureau, [TIGERweb generalized county outlines](https://tigerweb.geo.census.gov/arcgis/rest/services/Generalized_ACS2023/State_County/MapServer/11), retrieved 2026-12-28 | New Jersey and neighbouring New York counties, clipped to the map area |
| `station_neighbourhoods.csv` | the 1,200 study stations and the areas above | point in polygon on the original, unsimplified borders; 67 areas contain stations |
| `vendor/` | Leaflet 1.9.4 | JavaScript and CSS as published, licence included |

Street tiles come from OpenStreetMap at street zoom only and are credited on the map.
