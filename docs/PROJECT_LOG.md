# Project log

Decisions made, what is still to do, and what has been finished. Newest
first within each section.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-11 | `Bearing.sharpness` redefined as normalised coherence P_max / (pairs * bins) in [0, 1]; `App.min_sharpness` default 0.15 (was 3.0) | The old (max - mean) / std was 1.2-3.0 for sources and 1.5-2.6 for noise, so no threshold or test could separate them. Frame build, T1 may overrule |
| 2026-12-11 | `sim.bearing_from` returns (-180, 180] (was [-180, 180)) | A source straight behind the array returned -180; the doc comment said +180. Clear bug fix by the frame build |
| 2026-12-11 | Added stubs `app.run_doa_monitor`, `app.run_service` (M6) and `classify.cli_main` (M9) | `cli.py` referenced them; the brief asked for them |
| 2026-12-11 | M4 test sources fill the whole 300-4000 Hz search band | PHAT whitens empty bins into noise, so a narrower source gave 11 degrees error at +/-75 on the Eye. Real speech will do worse than the tests |
| 2026-12-11 | App runs on the Pi 5 (native venv + systemd, no Docker); tests on synthetic signals in WSL | Measured: Pi gives 4 distinct channels per array; Windows and WSL do not. See DESIGN.md |
| 2026-12-11 | numpy-only DSP, 16 kHz, DDP over UDP 4048, 7 A software cap, stdlib HTTP API, numpy classifier | See DESIGN.md decisions table. Owner approved the frame plan |

## Rows written during the work

What implementers record while building (contract gaps they filled, frozen
things they dispute, work outside their milestone, public items they added,
friction) is not in this file. It is one JSON object per line in
[log.jsonl](log.jsonl), so that `scripts/check` can read it and it can be
queried:

```bash
jq -c 'select(.settled == null)' docs/log.jsonl        # still open
jq -r 'select(.kind == "gap") | [.milestone, .where, .chose, .settled] | @tsv' docs/log.jsonl
```

The row format is in [AGENTS.md](../AGENTS.md#log-rows). At each checkpoint
the reviewer adds a `settled` field to every open row. A ruling that needs
more than a phrase goes in "Decisions" above.

## TODO

- **Wire the voice trigger into ledroom run (M14 follow-up)**
  (2026-12-12). M14 merged (PASS, 469 tests) but cli run / run_service
  never build PhraseSpotter or EventLog: App(voice=..., events=...) seams
  exist, nothing passes them, and room.toml has no [voice] model_dir. Fix:
  in run, if a configured Vosk model dir exists build
  PhraseSpotter(model_dir) and EventLog() and pass both to App and the
  API. Then on the Pi: pip install vosk, fetch
  vosk-model-small-en-us-0.15; on the PC: run pc/render_hal_audio.py then
  pc/hal_voice.py. Also delete the last docs/log.jsonl row (bogus M14
  deviation, per its implementer). Frame lesson: the if-then row 'For:
  line needs behaviour no milestone owns' was not applied to the run
  wiring.
- **Finish WLED/Pi bring-up for checkpoint C** (2026-12-12). WLED at
  100.71.20.252 (The Station, set via Improv 2026-12-12) needs a DHCP
  reservation; both outputs GPIO16/GPIO2 mirrored at 300 LEDs until the
  strip's pin is known; Pi config/room.toml path is a placeholder until
  the user gives the hung strip's geometry; then checkpoint C (test modes
  + ledroom calibrate with PS3 Eye; its /dev/videoN moves between boots, see `calib.EYE_DEVICE`). Configure WLED from the
  PC: Tailscale CGNAT rule drops LAN replies on the Pi.
- Checkpoint B owner step: clap calibration (bearing sign, channel order, Kinect `mic_x`, `gain_db`).
- Hand-checked at Checkpoint B, not tested: `ArrayStream`, `list_devices`, `record`, `run_doa_monitor`, `run_service`, the dashboard page.
- Create the GitHub repo and push `frame/ledroom` after T1 review (not done by the frame build).

## Done

- 2026-12-11: frame written (stubs, tests M0-M9, frame.toml, docs); M0 passes.
