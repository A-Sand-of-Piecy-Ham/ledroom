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
    from .netfind import led_host

    host = args.host or led_host(cfg)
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
    from .calib import EYE_DEVICE

    device = args.device or EYE_DEVICE
    if args.walls:
        from .calib import run_wall_calibration

        try:
            walls = tuple(int(v) for v in args.walls.split(","))
            z_range = tuple(float(v) for v in args.z_range.split(",")) if args.z_range else None
        except ValueError:
            print("--walls takes two marker ids like 8,1; --z-range two heights like 2.1,2.6")
            return 2
        if len(walls) != 2 or (z_range is not None and len(z_range) != 2):
            print("--walls takes two marker ids like 8,1; --z-range two heights like 2.1,2.6")
            return 2
        if args.views:
            from .calib import run_view_calibration as run_wall_calibration  # M18, interactive
        return run_wall_calibration(
            cfg,
            device,
            args.camera,
            args.markers,
            walls,
            args.out,
            z_range=z_range,
            pitch=args.pitch,
            level=args.level,
        )
    return run_calibration(cfg, device=device, out=args.out, level=args.level)


def _classify(args) -> int:
    from .classify import cli_main

    return cli_main(args.rest)


def build_parser() -> argparse.ArgumentParser:
    """The `ledroom <group> <command>` parser; each command sets `fn` to its handler."""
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
    cal.add_argument(
        "--device", help="V4L2 camera; default: the PS3 Eye by its /dev/v4l/by-id name"
    )
    cal.add_argument("--camera", default="eye", help="intrinsics name in config/cameras/")
    cal.add_argument("--walls", help="two wall marker ids, e.g. 8,1: fit the strip to the walls")
    cal.add_argument("--markers", default="config/markers.survey.toml", help="surveyed markers")
    cal.add_argument("--z-range", help="strip height bounds lo,hi in metres (default: markers')")
    cal.add_argument("--pitch", type=float, help="LED pitch in metres, if known (default: fit)")
    cal.add_argument(
        "--views",
        action="store_true",
        help="with --walls: several camera spots, every LED lit at once (Gray code), pooled fit",
    )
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
    """Parse `argv` and run the chosen command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
