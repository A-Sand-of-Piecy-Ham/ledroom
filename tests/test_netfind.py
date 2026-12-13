"""Finding the WLED by MAC: the pure parsers (resolve_host needs a network; checked on the Pi)."""

import pytest

from ledroom import netfind

NEIGH = """\
100.71.20.252 dev wlan0 INCOMPLETE
100.71.20.4 dev wlan0 lladdr 20:9b:a9:8c:c5:1c STALE
100.71.20.1 dev wlan0 lladdr 78:9a:18:4f:d6:6c REACHABLE
100.71.20.99 dev wlan0 lladdr 20:9b:a9:8c:c5:1c FAILED
"""

ADDR = """\
1: lo    inet 127.0.0.1/8 scope host lo\\       valid_lft forever preferred_lft forever
3: wlan0    inet 100.71.20.52/24 brd 100.71.20.255 scope global dynamic noprefixroute wlan0
4: tailscale0    inet 100.64.97.49/32 scope global tailscale0
"""


def test_norm_mac_forms():
    assert netfind.norm_mac("20-9B-A9-8C-C5-1C") == "20:9b:a9:8c:c5:1c"
    assert netfind.norm_mac("209ba98cc51c") == "20:9b:a9:8c:c5:1c"
    with pytest.raises(ValueError):
        netfind.norm_mac("20:9b:a9")


def test_parse_neigh_drops_entries_without_lladdr():
    entries = netfind.parse_neigh(NEIGH)
    assert ("100.71.20.4", "20:9b:a9:8c:c5:1c", "STALE") in entries
    assert all(ip != "100.71.20.252" for ip, _, _ in entries)


def test_find_ip_fresh_only_skips_stale_and_failed():
    entries = netfind.parse_neigh(NEIGH)
    assert netfind.find_ip(entries, "20:9B:A9:8C:C5:1C", fresh_only=True) is None
    assert netfind.find_ip(entries, "20:9b:a9:8c:c5:1c", fresh_only=False) == "100.71.20.4"


def test_find_ip_prefers_reachable_over_stale():
    entries = [
        ("10.0.0.5", "aa:bb:cc:dd:ee:ff", "STALE"),
        ("10.0.0.6", "aa:bb:cc:dd:ee:ff", "REACHABLE"),
    ]
    assert netfind.find_ip(entries, "aa:bb:cc:dd:ee:ff", fresh_only=False) == "10.0.0.6"


def test_parse_subnets_keeps_only_global_lan():
    subnets = netfind.parse_subnets(ADDR)
    assert [str(s) for s in subnets] == ["100.71.20.52/24"]


def test_resolve_host_without_mac_is_identity():
    assert netfind.resolve_host("wled.local", "") == "wled.local"
