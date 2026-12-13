"""Find the WLED controller by its hardware (MAC) address.

The room network hands out addresses by DHCP and we cannot reserve one, so the
controller's IP changes when it rejoins. Its MAC does not. The kernel's neighbor
(ARP) table maps IP to MAC for every host the Pi has exchanged a packet with;
when the MAC is not there, one UDP packet to every address of the local subnet
makes the kernel ARP for each, and the table is read again.

ARP works below the firewall, so this finds the controller even while
Tailscale's ts-input chain drops replies from the LAN (the LAN sits inside
100.64.0.0/10, which Tailscale claims).

The parsers are pure; `resolve_host` is the only function that touches the
system (`ip`, sockets) and is not run by the tests.
"""

from __future__ import annotations

import ipaddress
import socket
import subprocess
import sys
import time

# Neighbor states in order of trust: a confirmed entry beats one not checked lately.
_FRESH = ("PERMANENT", "REACHABLE", "DELAY", "PROBE")
_OK = (*_FRESH, "STALE")
MAX_SWEEP = 1024  # hosts; a larger subnet is not swept
DISCARD_PORT = 9  # UDP discard: the packet only exists to trigger ARP


def norm_mac(mac: str) -> str:
    """Lower-case, colon-separated; accepts '-' or no separators. ValueError if not 6 bytes."""
    hexs = mac.strip().lower().replace("-", "").replace(":", "").replace(".", "")
    if len(hexs) != 12 or any(c not in "0123456789abcdef" for c in hexs):
        raise ValueError(f"not a MAC address: {mac!r}")
    return ":".join(hexs[i : i + 2] for i in range(0, 12, 2))


def parse_neigh(text: str) -> list[tuple[str, str, str]]:
    """`ip -4 neigh` output -> [(ip, mac, state)], entries without a lladdr dropped."""
    out = []
    for line in text.splitlines():
        f = line.split()
        if "lladdr" not in f or not f:
            continue
        mac = f[f.index("lladdr") + 1]
        out.append((f[0], norm_mac(mac), f[-1].upper()))
    return out


def find_ip(entries: list[tuple[str, str, str]], mac: str, fresh_only: bool) -> str | None:
    """The IP holding mac, preferring the most trusted state; None if absent."""
    want = norm_mac(mac)
    states = _FRESH if fresh_only else _OK
    hits = [(states.index(s), ip) for ip, m, s in entries if m == want and s in states]
    return min(hits)[1] if hits else None


def parse_subnets(text: str) -> list[ipaddress.IPv4Interface]:
    """`ip -4 -o addr` output -> the global-scope IPv4 interfaces (no loopback, no /32)."""
    out = []
    for line in text.splitlines():
        f = line.split()
        if "inet" not in f or "global" not in f:
            continue
        iface = ipaddress.IPv4Interface(f[f.index("inet") + 1])
        if iface.network.prefixlen < 32 and not iface.ip.is_loopback:
            out.append(iface)
    return out


def _run(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout


def _sweep(subnets: list[ipaddress.IPv4Interface]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setblocking(False)
        for iface in subnets:
            if iface.network.num_addresses > MAX_SWEEP + 2:
                continue
            for host in iface.network.hosts():
                if host != iface.ip:
                    try:
                        s.sendto(b"", (str(host), DISCARD_PORT))
                    except OSError:
                        pass  # buffer full or unreachable: that host's ARP is skipped


def resolve_host(host: str, mac: str, wait_s: float = 2.0, log=None) -> str:
    """The controller's current IP: looked up by mac, else host.

    mac "" returns host unchanged. Otherwise: a fresh neighbor entry for mac wins;
    if there is none, sweep the local subnets, wait wait_s for ARP replies, and
    take any non-failed entry. Not found: log it and return host.
    """
    if not mac:
        return host
    log = log or (lambda m: print(m, file=sys.stderr))
    try:
        ip = find_ip(parse_neigh(_run("ip", "-4", "neigh")), mac, fresh_only=True)
        if ip is None:
            _sweep(parse_subnets(_run("ip", "-4", "-o", "addr")))
            time.sleep(wait_s)
            ip = find_ip(parse_neigh(_run("ip", "-4", "neigh")), mac, fresh_only=False)
    except (OSError, subprocess.SubprocessError) as e:
        log(f"leds.mac lookup failed ({e}); using leds.host {host}")
        return host
    if ip is None:
        log(f"leds.mac {mac} not found on the local network; using leds.host {host}")
        return host
    if ip != host:
        log(f"leds.mac {mac} is at {ip} (leds.host says {host})")
    return ip


def led_host(cfg) -> str:
    """resolve_host for a Config's [leds] table."""
    return resolve_host(cfg.leds.host, cfg.leds.mac)
