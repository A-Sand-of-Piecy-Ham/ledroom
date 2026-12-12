"""Command line: `ledroom <group> <command>`. Dispatch is frame (M0); handlers belong to milestones.

ledroom leds markers [--config C]        light the calibration pattern (M0)
ledroom audio list                        input devices (M2)
ledroom audio record SECONDS OUTDIR       one WAV per array (M2)
ledroom doa [--config C]                  print live bearings per array (M6)
ledroom run [--config C] [--replay DIR]   the app plus its HTTP API (M6)
ledroom classify train|predict ...        sound classifier (M9)
"""

from __future__ import annotations

import argparse
import sys

DEFAULT_CONFIG = "config/room.toml"


def _leds_markers(args) -> int:
    from .config import load_config
    from .ddp import DdpSender
    from .effects import markers

    cfg = load_config(args.config)
    host = args.host or cfg.leds.host
    sender = DdpSender(host, cfg.leds.port)
    sender.send(markers(cfg.leds.count))
    sender.close()
    print(f"sent markers to {host}:{cfg.leds.port} ({cfg.leds.count} LEDs)")
    return 0


def _audio_list(args) -> int:
    from .capture import list_devices

    print(list_devices())
    return 0


def _audio_record(args) -> int:
    from .capture import record
    from .config import load_config

    cfg = load_config(args.config)
    for p in record(cfg.arrays, cfg.audio.rate, args.seconds, args.outdir):
        print(p)
    return 0


def _doa(args) -> int:
    from .app import run_doa_monitor

    return run_doa_monitor(args.config)


def _run(args) -> int:
    from .app import run_service

    return run_service(args.config, replay=args.replay)


def _calibrate(args) -> int:
    from .calib import run_calibration
    from .config import load_config

    cfg = load_config(args.config)
    return run_calibration(cfg, device=args.device, out=args.out, level=args.level)


def _classify(args) -> int:
    from .classify import cli_main

    return cli_main(args.rest)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ledroom")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    sub = p.add_subparsers(dest="group", required=True)

    leds = sub.add_parser("leds").add_subparsers(dest="cmd", required=True)
    m = leds.add_parser("markers")
    m.add_argument("--host", help="override leds.host")
    m.set_defaults(fn=_leds_markers)

    audio = sub.add_parser("audio").add_subparsers(dest="cmd", required=True)
    audio.add_parser("list").set_defaults(fn=_audio_list)
    r = audio.add_parser("record")
    r.add_argument("seconds", type=float)
    r.add_argument("outdir")
    r.set_defaults(fn=_audio_record)

    cal = sub.add_parser("calibrate", help="find each LED with the camera; write the LED map")
    cal.add_argument("--device", default="/dev/video9", help="V4L2 camera (PS3 Eye)")
    cal.add_argument("--out", default="config/led_map.json")
    cal.add_argument("--level", type=int, default=80, help="test LED brightness 0..255")
    cal.set_defaults(fn=_calibrate)

    sub.add_parser("doa").set_defaults(fn=_doa)
    run = sub.add_parser("run")
    run.add_argument("--replay", help="directory of <array name>.wav files instead of live capture")
    run.set_defaults(fn=_run)

    c = sub.add_parser("classify")
    c.add_argument("rest", nargs=argparse.REMAINDER)
    c.set_defaults(fn=_classify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
