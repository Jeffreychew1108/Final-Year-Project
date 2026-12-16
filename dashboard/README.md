# Air compressor dashboard

Follow the [setup instructions](../README.md#run-the-dashboard) to prepare the data or upgrade an existing V1 or V2 cache using `python dashboard/prepare_dashboard.py --upgrade-v3`. Run `.venv-dashboard/bin/python dashboard/sensor_reference.py` after preprocessing to calculate the February–March sensor averages by intake-valve state. Start the app from the repository root with `.venv-dashboard/bin/python -m streamlit run dashboard/app.py`.

## Monitor

Choose a date range to review the recorded telemetry. The four sensor cards show the latest observation in the range. Select a green or orange period on the timeline to review its sensor readings and scores. The cards show the last reading in a green period or the peak reading in an orange alert episode. Choose Entire range to return to the date range. The smaller value on each card is the February–March mean for the same intake-valve state. Selecting a card changes the sensor shown beside the equipment schematic.

A score above 1 marks a V3 alert. The IF ratio must exceed 1 and the DAE ratio must exceed 1.02. At least one of these conditions must also hold.

- IF reaches 1.12 times its cutoff.
- The 30-minute median oil share of DAE reconstruction error is at most 40%.
- Both models have agreed continuously for at least 60 seconds and oil temperature reached 81.55 °C within the last 60 minutes of this run.

The temperature threshold comes from the training records. Disagreement resets the timer and peak. Recording gaps over 20 seconds and segment changes reset the history. Orange points mark readings at flagged timestamps.

## Alert investigation

Select an episode and inspect its first, peak or last reading. The observation table gives the value, unit and same-state average for each sensor. The reconstruction-error chart shows which signals the autoencoder reconstructed poorly at that observation. The alert reason identifies the condition that passed. The oil error share uses the last 30 minutes of observations. The peak is a measured temperature in °C during continuous model agreement. An engineer can use these signals to decide what to inspect.

## Historical alert precision

Monitor and Alert investigation show historical precision for the selected record period. The caption gives the number of flagged readings inside documented failure windows and the total number of flagged readings for that period. Model performance expands to show recall, F1, average precision, and detection delays.

Use the sidebar to change between Railway operations and Original layout. Night mode is available in both layouts.

## Investigation and exports

Both views use Combined V3 for scores, alerts and exports. V1 and V2 remain available in the historical comparison. July informed the filter design, so the replay is exploratory. Changing dates clears the selected timeline interval. The comparison panel reports the entire record period, even for a one-day selection.

Recording gaps list consecutive observations more than 20 seconds apart. The indicator cannot infer missing readings before the first observation or after the last one. Alert investigation includes interval history, exact elapsed time and the recorded cycle and segment. These are preprocessing identifiers, separate from the forest’s running-cycle identifiers.

For a worked example, select Jul 15, Alert investigation, episode 9, First alert. At 14:29:41 the models had agreed for 90 seconds and the peak oil reading was 81.575 °C. The episode began before the 14:30 reference window. The July 15 view includes 1,637 flagged readings, of which 1,585 fall within that window. Expand the comparison to check oil temperature against the same-state average. The CSV contains every flagged row in that episode, including the seven squared errors and the component ratios (divide dae_score by 1.02 for the effective ratio). The V3 CSV also includes agreement seconds, the recent peak, the override flag and the shared oil error statistic (`combined_v2_oil_share`). The PDF summarises the selected evidence point. Use the detector and split in the filename when comparing episodes.
