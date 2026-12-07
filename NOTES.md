# Interview notes

## 30-second summary
A daily-file data-quality pipeline in pandas. Each file is read as text into bronze,
with file name and line number, and a file with the wrong columns is rejected whole.
Rows are checked against rules from a YAML config. Bad rows go to a quarantine table
with every failed rule as the reason, and good rows become typed silver data. A gold
table of daily metrics is built with DuckDB SQL, and unusual days are flagged by a
rolling z-score and an Isolation Forest. I measured everything against errors I
injected on purpose into a public dataset, and I report where the ML is worse.

## Design choices and why
- **Read everything as text in bronze.** If pandas guesses types, `"6 pcs"` turns into
  NaN and the evidence is lost. Keeping text means the quarantine shows exactly what was sent.
- **File name + line number as the row key.** This is how you trace a row back to the
  source file, and it let me match the answer keys without adding a fake ID column.
- **Duplicates: keep the first occurrence and quarantine later copies.** The injector
  puts copies after originals, like a resent row. (I first shuffled copies, then
  realised that would mis-score: the pipeline would quarantine the original.)
- **Cancellations and missing customer IDs are not errors.** They're real business
  events and guest buyers. Quarantining them would inflate the error rate.
- **Clean reference first, then inject.** Without known-good rows you can't measure
  false positives. The trade-off is that the false-positive rate is optimistic.
- **Same features for both anomaly methods**, so the comparison is about the method,
  not the inputs.
- **Weekday handling.** The shop almost never sends a file on Saturday. Sunday and
  Friday are smaller days (median about 1,165 and 1,280 rows, versus 1,550 to 1,680 on
  Monday, Tuesday and Thursday, training period). The z-score compares Sundays with Sundays. Isolation Forest sees
  "value divided by the training median for this weekday".
- **No leakage.** z-score uses `shift(1)`, so a day never sees itself or later days.
  The scaler, model and weekday medians are fitted on training days only. Tests change
  the future and check that the past doesn't change.
- **contamination = 0.03 fixed before testing.** 0.01 and 0.05 appear only as a
  sensitivity check. Picking the best one from test results would be tuning on the answers.

## Isolation Forest in plain words
It builds many random trees. Each tree keeps splitting the days on a random feature at a
random value. An unusual day gets separated after only a few splits, so a short average
path means unusual. `contamination` is the share of training days treated as unusual,
which sets the score cut-off. `n_estimators=200` is the number of trees.
`random_state=42` makes runs repeatable.

## Results I can defend
- Rows: all 36,891 injected bad rows caught, 0 of 990,994 good rows flagged. That's
  expected, because the rules were written for those error types. It proves the
  pipeline does what it says, not real-world accuracy.
- Days (test period, 10 injected): z-score caught 10 with 29 false alarms. Isolation
  Forest caught 7 with 6 false alarms. **ML had better precision but worse recall; it
  did not simply beat the baseline.**
- Most z-score false alarms were in autumn 2011, when seasonal growth outran an
  8-week window.
- Missing-file alerts landed on UK bank holidays. A real system would add a holiday calendar.

## Changes made after seeing outputs (disclosed)
- The calendar's open-weekday cut-off moved from 0.9 to 0.5. Monday had a file in 88% of
  training weeks (bank holidays), so 0.9 wrongly marked Monday as closed. I checked only
  the training calendar, not the answer keys.
- The last source day (2011-12-09) was excluded from injected unusual days, because the
  source data already stops at midday that day.

## What I'd do next
A holiday calendar; a seasonally adjusted baseline (e.g. compare with the same week last
year); retraining Isolation Forest on a rolling window; rules for errors I didn't inject
(e.g. unknown country, price far from the product's usual price); and running on a
scheduler with alerts.
