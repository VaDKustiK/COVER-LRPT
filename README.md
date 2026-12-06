# COVER-LRPT

An offline ground-station CLI for METEOR-M2-3 and METEOR-M2-4. It predicts passes, matches coastlines in decoded LRPT channel-2 imagery, and uses observations across passes to test and publish a local mean-motion update. Each decision has a stored report.

The station uses SGP4 mean elements in OMM-compatible JSON. It also publishes GP CSV for SatDump. Manual geometry commands take an explicit OMM JSON file via `--orbit`. For an older pass, supply a seed appropriate to its date. Existing SatDump recordings can be read as they are. CelesTrak documents the transition from two-line elements, including the legacy format’s five-digit catalogue number and two-digit year limits. [CelesTrak GP format guidance](https://celestrak.org/NORAD/documentation/gp-data-formats.php)

## Command line

From a checkout with uv installed, run:

```sh
uv sync --locked
uv run cover-lrpt --help
uv run cover-lrpt station --help
uv run cover-lrpt station process --help
```

The top-level help lists every command. Each command has its own help. From an activated project environment you can type `cover-lrpt` directly. From the checkout, `uv run python main.py` accepts the same commands.

### Automatic station startup

Copy `.env.example` to `.env`. Fill in `STATION_LAT`, `STATION_LON`, `STATION_ALT` and `STATION_ARCHIVE` (the parent of your decoded pass folders). The default layout expects native SatDump output. For ROSARP recordings set `STATION_ARCHIVE_LAYOUT=rosarp`. Then run:

```sh
uv run cover-lrpt start
```

The first run initializes both satellites. With `STATION_SEED_OMM=auto`, startup uses `latest_omms.json` beside the environment file or downloads the initial pair if the file is missing. For offline setup, set `STATION_SEED_OMM` to your local seed JSON path. Restarts use the saved active orbits. The worker watches for completed passes, runs the CV and refinement pipeline when due, and publishes qualifying updates. SatDump must be configured separately to record, decode and consume the local orbit feed (see “Connect SatDump autotrack” below).

Use `start --once` to run one cycle and exit, or `start --env-file /path/to/station.env` to run a particular station. Relative paths in the file resolve beside it.

### Manual commands

```sh
uv run cover-lrpt station status
uv run cover-lrpt station process PASS_FOLDER_NAME
uv run cover-lrpt station report --norad 57166
uv run cover-lrpt map --help
uv run cover-lrpt match --help
```

Both `start` and `station` read `.env` in the current directory. To inspect another station, select its file explicitly, for example `cover-lrpt station --env-file /path/to/station.env status`.

For next-pass prediction, copy `.env.example` to `.env` and enter your station coordinates. Run `uv run cover-lrpt fetch-omms` with internet access to create the local orbit file, then run `uv run cover-lrpt next-pass`.

For an offline coastline overlay, supply your own decoded pass folder and local OMM:

```sh
uv run cover-lrpt map /path/to/pass --orbit /path/to/orbit.json --timing fitted --output outputs/example
```

Use a new output directory. The dataset audit takes your own pass list via `--selection` and defaults to `dataset_policy.json`. Coastline data comes from Natural Earth.

To study which small orbital changes can be distinguished from clock and pointing offsets, run the offline diagnostic on the development group in your audit manifest.

```sh
uv run cover-lrpt measurement-study --archive /path/to/archive --manifest /path/to/selected_passes.json --orbit /path/to/orbits.json --output outputs/feasibility.json
```

This reports synthetic grid sensitivities per pass. Supply `--picks reader.json` once per independent reader to include raw channel-2 measurements and paired disagreements. Each sheet identifies the reader, original image bytes and reference vertices. The input fields and examples are in `tests/test_measurement_study.py`. Reported pixel shifts describe local sensitivity and the command writes a diagnostic report.

To locate known coastal features automatically in an original channel-2 image:

```sh
uv run cover-lrpt match /path/to/pass --orbit /path/to/orbit.json --output outputs/coast-matches.json
```

The offline matcher projects the named vertices in `coastal_landmarks.json` using the fitted row times. It searches for a local coastline translation within ±24 pixels. The JSON records the predicted and measured column and row, a rejection reason for unsuccessful searches, and input hashes. Accepted positions are experimental image measurements. The input orbit stays fixed. Supply `--catalog` to use another list of named vertices on the same pinned map.

To test whether a small SGP4 mean-motion change could be recovered across passes, run the restricted orbit trial on an audited development manifest:

```sh
uv run cover-lrpt orbit-trial --archive /path/to/archive --manifest /path/to/selected_passes.json --orbit /path/to/initial-orbits.json --output outputs/orbit-trial.json
```

Supply one initial OMM per satellite in the file, with its epoch preceding that satellite's first pass. The CLI holds that starting orbit across passes, fits an injected change on the first synthetic pass and scores subsequent passes against fixed-orbit and clock-only predictions. Two optional `--picks` arguments add a diagnostic on paired, usable landmarks from independent readers. Supply the primary reader first. Only synthetic data supply an orbital correction in this experiment.

For a conditional offline station replay, first issue forecasts from the saved restricted-trial report and your station coordinates in `.env`. Choose a first issue time after all development passes in that report. Then score the saved forecasts against a local archive. For example, a two-origin replay starting at noon UTC uses the following commands (substitute your dates and paths).

```sh
uv run cover-lrpt replay forecast --trial outputs/orbit-trial.json \
  --first-origin 2026-10-06T12:00:00Z --origins 2 --cadence-hours 48 --output outputs/forecast.json
uv run cover-lrpt replay score --forecast outputs/forecast.json \
  --archive /path/to/archive --output outputs/replay-scores.json
```

Each issue predicts station contacts in 24-, 48- and 72-hour windows (±6 hours). The forecast file contains the station coordinates and frozen elements. Scoring records missing contacts, unusable recordings and decoded timing coverage. To include image diagnostics, supply `--image-passes` with a JSON array of pass folder names chosen before scoring. A trial with a previously fitted clock also supports paired comparisons at the same CV landmark pixels. Use new output filenames for each run. Historical availability of the training inputs is an explicit assumption.

## Run an offline ground station

The station worker predicts the next qualifying contact for each METEOR satellite and periodically evaluates its latest decoded channel-2 pass. Reception and decoding are handled by your existing receiver and SatDump. The station uses a local SQLite database for its active OMMs, revision history, forecasts and CV reports.

To initialize from an explicit seed pair and inspect the first cycle manually, use the same `.env` as for automatic startup.

```sh
uv run cover-lrpt station init --omm latest_omms.json
uv run cover-lrpt station run --once
uv run cover-lrpt station status
```

The default evaluation interval is 48 hours for both satellites. To change only M2-4 to 72 hours, set `STATION_INTERVAL_HOURS_59051=72` in `.env` and restart the worker. The default archive layout is SatDump. `STATION_ARCHIVE_LAYOUT=rosarp` reads `<unix>_<UTC>_<NORAD>/satdump_output/MSU-MR/product.cbor`. When due, the worker selects the newest decoded pass for each satellite. It waits for quiet input files, rechecks them after measurement, and records the outcome against the active orbit revision. With no new product, the worker stays due. If several passes arrived while it was offline, it evaluates the latest one. Pass forecasts refresh independently of this cadence. Times are UTC, and `status` includes the cached forecast expiry as Unix seconds.

### Connect SatDump autotrack

SatDump schedules reception and decodes the signal. COVER-LRPT reads the finished imagery from disk and publishes a local orbit feed that SatDump can refresh. This integration targets builds with `kepler_settings.urls_to_fetch`, GP CSV import, and CBOR MSU-MR products.

1. Set `STATION_ARCHIVE_LAYOUT=satdump` and point `STATION_ARCHIVE` at the live output directory. Enable channel-2 PNG and product output in SatDump's METEOR LRPT pipeline. The worker reads `dataset.json` and `MSU-MR/product.cbor` inside each native pass folder.
2. Run `cover-lrpt start --once`, then `cover-lrpt station satdump-config` to print the settings for SatDump.
3. With SatDump closed, merge the printed keys into a dedicated two-METEOR profile's `settings.json`. The fragment sets the station location, live processing path and local Kepler feed, clears the per-NORAD download list and blanks the optional Space-Track credentials. It selects a four-hour SatDump refresh interval. Keep your SDR, LRPT pipeline and satellite selections in SatDump. If your autotrack command specifies its own `output_folder`, point that at the same `STATION_ARCHIVE` path. A dedicated fresh profile also avoids existing newer element epochs taking precedence over the local feed.
4. Start SatDump autotrack and run `cover-lrpt start`. Both processes need access to the configured directories and the same local feed path. For database `.station/station.sqlite3`, the feed is `.station/station.sqlite3.omms.csv`. COVER-LRPT replaces it when the active orbit changes. SatDump reads it at its next Kepler refresh. COVER-LRPT's default 48-hour image evaluation interval is configured separately.

For the first connected check, confirm that SatDump logs a successful local Kepler import for both satellites. After a completed pass, inspect `station report --norad 57166` or `59051` for the pass name, input hashes and decision. After an update, verify the active mean motion and epoch in SatDump before relying on the next recording window. The tested desktop build still attempted a Space-Track fallback for old epochs and used the local feed when offline. Other builds can differ in their updater and caching behavior. [SatDump autotrack](https://github.com/SatDump/SatDump.Docs/blob/master/autotrack.rst) · [Kepler updater](https://github.com/SatDump/SatDump/blob/master/src-core/db/kepler/kepler_handler.cpp)

### From CV observations to updated OMMs

Both the scheduled worker and `process` fit **mean motion** using signed coastline displacements from two to four earlier passes of the same satellite and orbit revision. Each pass needs at least three supported matches. The fitted candidate is stored before a later pass is measured. The station activates it if its nonlinear SGP4 predictions on that later pass improve over the original orbit, a transferred clock adjustment and the timing/pointing comparison by the configured pixel margin. The local GP/OMM JSON retains the original epoch and the other mean elements. The station labels its own updates with originator `COVER-LRPT`.

**The published file is next to the database:** for `.station/station.sqlite3` it is `.station/station.sqlite3.omms.json`. It contains the active pair, is replaced atomically, and is reconciled from SQLite when the worker restarts. The original seed file remains a separate input. `export` also prints the active pair. On an existing station, earlier reports remain accessible. The fitter starts accumulating compatible observations as new passes are processed.

For historical recordings, use a separate station database and process named folders from oldest to newest. This bypasses the polling interval for those explicit observations. The archive path and the initial OMM must be appropriate to the dates.

```sh
.venv/bin/cover-lrpt station --env-file /path/to/archive.env process PASS_FOLDER_NAME
.venv/bin/cover-lrpt station --env-file /path/to/archive.env analysis --norad 57166 > m23-analysis.json
.venv/bin/cover-lrpt station --env-file /path/to/archive.env report --norad 57166 --pass-name PASS_FOLDER_NAME
```

The chronological analysis includes attempted rates, training pass IDs, decision reasons, validation scores and published revision IDs. A pass report also includes the measured pixels, map vertices, sensitivities, input fingerprints and provisional OMM when one was fitted. An accepted CV match can still be a false identification. The validation score uses the same matched sites for each model, so its improvement measures image alignment. Independent tracking or simulated truth can test physical orbit accuracy.

By default the fit allows each pass its own clock, roll, pitch, yaw and scan-duration error. The current engineering margins are 4.25 px for M2-3 and 7.05 px for M2-4, based on the development reader comparisons. An optional satellite-specific calibration can specify a documented upper bound on the combined pixel displacement from those five effects and a measurement margin. Its validity interval must cover the observations. The example below describes the ideal artificial camera used in the positive control. Apply a real calibration only when its own evidence supports the numbers.

```dotenv
STATION_IMAGE_CALIBRATION='{"59051":{"source":"Ideal simulated sensor","from_utc":"2026-09-29T00:00:00Z","until_utc":"2026-10-09T00:00:00Z","max_camera_shift_px":0.1,"measurement_margin_px":1.0}}'
```

### Test with artificial passes

To exercise the full pipeline from a checkout with dependencies installed, run this from the project root. Choose a new output directory.

```sh
.venv/bin/cover-lrpt demo --output outputs/demo
.venv/bin/cover-lrpt station --env-file outputs/demo/.env analysis --norad 57166
```

The demo creates two artificial seed orbits and three artificial scans per satellite. It processes them through the station CLI, writes the active pair to `outputs/demo/station.sqlite3.omms.json`, and compares their future positions with simulator truth in `outputs/demo/future.json`. Its calibration belongs to the artificial sensor. For the real archive, leave the example station configuration at its default unless you have independent timing and pointing measurements.

Render land/water images using the scan times and scanner layout of your decoded products. The simulator takes local seed elements and an injected change in rev/day. It writes artificial channel-2 images under `products/` and the evaluator's truth in a separate `truth.json`.

```sh
.venv/bin/cover-lrpt simulate render --orbit seeds.json --rate 0.000075 \
  --output outputs/simulation /archive/pass1 /archive/pass2 /archive/pass3 /archive/pass4
```

In a separate environment file set `STATION_ARCHIVE_LAYOUT=rosarp` and point `STATION_ARCHIVE` at `outputs/simulation/products`, initialize from `seeds.json`, and use `process` on each generated folder in chronological order. The station has no truth-file input. To test a correct orbit with camera error, render another campaign using `--clock 1 --roll 0.05` and the default rate of zero. For a physical-position check, supply the simulation directory and the station's exported OMMs after the run.

```sh
.venv/bin/cover-lrpt simulate check --simulation outputs/simulation --orbit seeds.json \
  --published .station/station.sqlite3.omms.json --output outputs/simulation-check.json
```

This compares SGP4 positions against known truth 24, 48 and 72 hours after the last simulated scan for each satellite. The renderer samples geographic coastlines in the forward sensor geometry. It shares the offline coastline and scanner physics with the estimator.

For an operator-supplied replacement, read the active revision from `status`, then use `promote`. To restore an earlier revision, read the updated status and use `rollback`. The following example assumes revision 1 was active and promotion returned revision 3.

```sh
.venv/bin/cover-lrpt station promote --norad 57166 --expect-revision 1 --omm replacement.json
.venv/bin/cover-lrpt station rollback --norad 57166 --expect-revision 3 --to-revision 1
```

Both operations check satellite identity, orbital fields and SGP4 propagation. Each activation creates a revision in a single transaction and invalidates that satellite’s cached forecast. Supplying an outdated expected revision fails without changing the active orbit. Keep the database on a local filesystem outside the decoded archive.

For unattended Linux use, `cover-lrpt.service` is a sample systemd user service. It runs `cover-lrpt start` using the `.env` in its working directory. The example checkout path is `%h/COVER-LRPT`. Adjust both paths in your copy to match your installation, install it under `~/.config/systemd/user/`, then run `systemctl --user daemon-reload` and `systemctl --user enable --now cover-lrpt.service`. A user manager configured for lingering can start it at boot before login. Inspect worker output with `journalctl --user -u cover-lrpt.service`.
