"""Product layer: the operational Energy Scheduling Assistant.

The research pipeline (src/agents) produces the study results. This package turns the same
methods into an application a user operates: upload or pick a dataset, validate it, configure
the facility, run the nine agents live for one forecast day, review and approve the
recommendation, and export a report. Every run is stored in a SQLite database.
"""
