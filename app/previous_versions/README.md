# Previous versions of the application

**To open the application, use the current version**: [guide](../README.md). The files below are kept for the record. They are exact
copies, they have not been changed, and the current application does not use them.

| Version | What it was | Files kept here |
|---|---|---|
| [streamlit_2026-12-27](streamlit_2026-12-27/) | First application, made with Streamlit: map of points, station panel, forecast curves, model information. | `app/app.py`, `app/README.md`, `requirements.txt` |
| [streamlit_map_2026-12-28](streamlit_map_2026-12-28/) | Second application, still with Streamlit: animated map of New York. | `app/app.py`, its map and style files, `app/README.md`, `Open dashboard.cmd`, `.streamlit/config.toml` |

`app/prepare.py`, `app/replay.py` and `app/__init__.py` did not change between the three versions, so they are not copied. The current version
replaced Streamlit with a local page. The reasons and the measurements are in
[APP-REDESIGN-01](../../evidence/APP-REDESIGN-01.md).

These versions are not meant to be run from this public copy: they need the state of the project's private repository at their date.
