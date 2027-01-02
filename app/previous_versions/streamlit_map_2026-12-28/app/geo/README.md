# New York borough outlines

The bundled GeoJSON is derived from the NYC Department of City Planning's [Borough Boundaries](https://data.cityofnewyork.us/City-Government/Borough-Boundaries/gthc-hcne/data)
dataset, retrieved 2026-12-28 from its [GeoJSON endpoint](https://data.cityofnewyork.us/resource/gthc-hcne.geojson).
The derivative retains all five boroughs in WGS 84. Rings were simplified at approximately 20 metres, very small islands
under 1,500 square metres were omitted, and coordinates were rounded to six decimal places. The outlines are for map
orientation and do not enter model training. Street tiles are attributed to OpenStreetMap in the app. The bundled
Leaflet 1.9.4 JavaScript and CSS match the checksums in the Leaflet Quick Start Guide. See the vendor license in this directory.
