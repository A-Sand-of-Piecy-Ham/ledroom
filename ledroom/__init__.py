"""ledroom: audio-reactive room LEDs with microphone-array speaker localization.

Pipeline: capture (4-ch arrays) -> features (music) and doa (bearings) -> locate
(room position) -> effects (RGB frame) -> ddp (UDP to WLED). docs/DESIGN.md has
the conventions every module shares.
"""
