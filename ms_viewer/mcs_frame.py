"""Decode the multichannel-scaler MCS1 v2.0 histogram wire format."""

import struct
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .data_model import PayloadParseError
from .trapping_parameters import TrapControls
from .waveform_data import WaveformData

MCS_HEADER = struct.Struct("<4sHHIIQ10IQ2I")
MCS_MAX_BINS = 31_457_280


@dataclass(frozen=True)
class MCSFrame:
    payload: bytes
    sequence: int
    bin_count: int
    dwell_ticks: int
    pass_count: int
    pass_preset: int
    system_clock_hz: int
    core_version: int
    config_flags: int
    status_flags: int
    error_flags: int
    trigger_delay_ticks: int
    accepted_triggers: int
    ignored_triggers: int

    @property
    def dt(self) -> float:
        return self.dwell_ticks / self.system_clock_hz

    @property
    def t0(self) -> float:
        return self.trigger_delay_ticks / self.system_clock_hz

    def to_waveform(
        self, trapping_parameters: TrapControls, selected_excitation_step: int = 0,
        collector_metadata: str | None = None, *, timestamp: datetime | None = None,
    ) -> WaveformData:
        counts = np.frombuffer(
            self.payload, dtype="<u4", offset=MCS_HEADER.size
        ).reshape(self.bin_count, 2)
        return WaveformData(
            t0=self.t0, dt=self.dt,
            channels={"MCS A": counts[:, 0], "MCS B": counts[:, 1]},
            timestamp=timestamp if timestamp is not None else datetime.now(timezone.utc),
            trapping_parameters=trapping_parameters,
            selected_excitation_step=selected_excitation_step,
            collector_metadata=collector_metadata,
            sample_unit="counts",
            instrument="mcs",
            mcs_frame=self,
        )


def decode_mcs_frame(payload: bytes) -> MCSFrame:
    """Validate the entire frame before its data can be plotted or forwarded."""
    if len(payload) < MCS_HEADER.size:
        raise PayloadParseError("MCS header is truncated")
    (
        magic, header_size, version, sequence, bins, dwell_ticks, pass_count,
        pass_preset, clock, core_version, config_flags, status_flags, error_flags,
        payload_bytes, crc, channel_count, trigger_delay, accepted, ignored,
    ) = MCS_HEADER.unpack_from(payload)
    if (magic, header_size, version, channel_count) != (b"MCS1", 80, 0x0200, 2):
        raise PayloadParseError("Unsupported MCS frame (expected MCS1 v2.0, two channels)")
    if not 4 <= bins <= MCS_MAX_BINS or payload_bytes != bins * 8:
        raise PayloadParseError("Invalid MCS bin count or payload size")
    if len(payload) != header_size + payload_bytes:
        raise PayloadParseError("MCS frame length mismatch")
    if not clock or not dwell_ticks:
        raise PayloadParseError("Invalid MCS clock frequency or dwell ticks")
    if zlib.crc32(memoryview(payload)[header_size:]) != crc:
        raise PayloadParseError("MCS payload CRC32 mismatch")
    if error_flags:
        raise PayloadParseError(f"MCS acquisition error flags: 0x{error_flags:08x}")
    return MCSFrame(
        payload, sequence, bins, dwell_ticks, pass_count, pass_preset, clock,
        core_version, config_flags, status_flags, error_flags, trigger_delay,
        accepted, ignored,
    )
