---
title: Energy Scheduling Assistant
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Day-ahead load forecasting and carbon-aware scheduling
---

# Energy Scheduling Assistant (ENGR 295A)

Interactive dashboard for a day-ahead decision support system that forecasts a
chemical facility's hourly energy load and recommends a 24-hour schedule that
cuts electricity cost and Scope 2 carbon emissions within seven operating limits.

* Eight pages: project overview, dataset, forecasting, optimization recommendation,
  carbon accounting, constraint safety, audit log, final summary.
* The **Optimization recommendation** page solves a new schedule live for any test day
  and cost/carbon weighting.

The base load is the public UCI household power dataset rescaled to plant size;
price, carbon intensity and operating limits are simulated. Results are illustrative
of the method, not a forecast for a real site.

Runs made from the dashboard are stored in the container and are reset whenever
the Space restarts.
