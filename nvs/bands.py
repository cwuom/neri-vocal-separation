"""Band splitting.

The F bins of the STFT are cut into K bands of unequal width: narrow at low frequencies, wide at high ones.
Adjacent bands of the same width form a "group", computed in one go with a grouped 1x1 convolution,
so the exported graph has only a few convolution nodes instead of one small matrix multiply per band.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class BandGroup:
    start: int   # first bin of the group
    width: int   # width of each band in the group (in bins)
    count: int   # number of bands in the group

    @property
    def end(self) -> int:
        return self.start + self.width * self.count


def make_band_groups(spec: Sequence[Tuple[int, int]], n_bins: int) -> List[BandGroup]:
    """spec is a list of (end bin, band width), ordered from low to high frequency."""
    groups: List[BandGroup] = []
    start = 0
    for end, width in spec:
        span = end - start
        if span <= 0 or span % width != 0:
            raise ValueError(f"band split does not divide evenly: start={start} end={end} width={width}")
        groups.append(BandGroup(start, width, span // width))
        start = end
    if start != n_bins:
        raise ValueError(f"band split does not cover all bins: {start} != {n_bins}")
    return groups


def num_bands(groups: Sequence[BandGroup]) -> int:
    return sum(g.count for g in groups)


def describe(groups: Sequence[BandGroup], sample_rate: int, n_fft: int) -> str:
    hz = sample_rate / n_fft
    lines = []
    for g in groups:
        lines.append(
            f"{g.start * hz:7.0f}-{g.end * hz:7.0f} Hz: {g.count:3d} bands, each {g.width:3d} bins ({g.width * hz:6.1f} Hz)"
        )
    return "\n".join(lines)
