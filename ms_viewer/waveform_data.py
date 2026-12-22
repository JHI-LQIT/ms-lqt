from datetime import datetime
from typing import Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from .mcs_frame import MCSFrame

import numpy as np

from .trapping_parameters import (
    TrapControls,
    calculate_freq_from_mz_and_rf,
    calculate_mz_from_rf_and_freq,
    calculate_mz_multiplier,
    calculate_rf_from_mz_and_freq,
)


class WaveformData:
    """
    Container for calibrated oscilloscope waveforms or MCS histograms.

    Attributes:
        t0 (float): Start time in seconds
        dt (float): Time step between samples in seconds
        time_ms (np.ndarray): Time values in milliseconds for the selected excitation step
        channels (Dict[str, np.ndarray]): Dictionary of channel names to amplitude arrays
        timestamp (datetime): Timestamp when the waveform was captured
        trapping_parameters (TrapControls): Trapping control parameters
        selected_excitation_step (int): Index of the excitation step used for m/z calculation
    """

    def __init__(
        self,
        t0: float,
        dt: float,
        channels: Dict[str, np.ndarray],
        timestamp: datetime,
        trapping_parameters: TrapControls,
        selected_excitation_step: int,
        collector_metadata: str | None = None,
        *,
        sample_unit: str = "mV",
        instrument: str = "picoscope",
        mcs_frame: "MCSFrame | None" = None,
    ):
        """
        Initialize WaveformData.

        Args:
            t0: Start time in seconds
            dt: Time step between samples in seconds
            channels: Dictionary mapping channel names to amplitude arrays
            timestamp: Capture timestamp
            trapping_parameters: TrapControls with basic controls and excitation steps
            selected_excitation_step: Index of the excitation step to use for m/z calculation (default: 0)
            collector_metadata: Optional JSON metadata from collector parameters topic
        Raises:
            ValueError: If parameters are invalid
        """
        if dt <= 0:
            raise ValueError("dt must be positive")

        if not channels:
            raise ValueError("At least one channel must be provided")

        # Validate all channels have the same length
        lengths = [len(data) for data in channels.values()]
        if len(set(lengths)) > 1:
            raise ValueError(
                f"All channels must have equal length. Got lengths: {lengths}"
            )

        self.t0 = t0
        self.dt = dt
        self.channels = channels
        self.sample_unit = sample_unit
        self.instrument = instrument
        self.mcs_frame = mcs_frame
        self.timestamp_source = "mqtt_receive" if instrument == "mcs" else "capture"
        self.timestamp = timestamp
        self.trapping_parameters = trapping_parameters
        self.selected_excitation_step = selected_excitation_step
        self.collector_metadata = collector_metadata

        # Compute time axis
        N = lengths[0]
        self.mz, self.f_AC_kHz, self.rf_amp_V0p, self.time_ms, start_index, n_samples = (
            self.calc_mcs_mz_values(dt, N, selected_excitation_step)
            if instrument == "mcs"
            else self.calc_mz_values(dt, N, selected_excitation_step)
        )

        # Cut channels to match m/z length and sort by m/z
        sorted_indices = np.argsort(self.mz)
        self.mz = self.mz[sorted_indices]
        self.f_AC_kHz = self.f_AC_kHz[sorted_indices]
        self.rf_amp_V0p = self.rf_amp_V0p[sorted_indices]
        self.time_ms = self.time_ms[sorted_indices]
        for key in self.channels:
            self.channels[key] = self.channels[key][
                start_index : start_index + n_samples
            ][sorted_indices]

    def __repr__(self):
        return (
            f"WaveformData(t0={self.t0}, dt={self.dt}, "
            f"channels={list(self.channels.keys())}, "
            f"n_samples={len(self.mz)}, "
            f"timestamp={self.timestamp.isoformat()}, "
            f"trapping_parameters={self.trapping_parameters}, "
            f"selected_excitation_step={self.selected_excitation_step})"
        )

    @property
    def _multiplier(self) -> float:
        """Calculate the m/z conversion multiplier from trap parameters.

        The multiplier is used in the formula: m/z = multiplier * V_RF / f_secular
        where multiplier = MZ_CALC_CONSTANT / (r0^2 * f_RF)
        """
        return calculate_mz_multiplier(
            self.trapping_parameters.basic_controls.r0_cm,
            self.trapping_parameters.basic_controls.f_RF_MHz,
        )

    def calc_mz_values(
        self, dt: float, N: int, step_index: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """
        Calculate m/z values from trapping parameters and time data.

        Args:
            dt (float): The time interval between samples.
            N (int): The number of samples.
            step_index (int): Index of the excitation step to use (default: 0).

        Returns:
            np.ndarray: The calculated m/z values.
            np.ndarray: The frequency array used in the calculation.
            np.ndarray: The RF amplitude array used in the calculation.
            np.ndarray: The time array (ms) aligned to waveform absolute time.
            int: The start index used in the calculation.
            int: The number of samples used in the calculation.
        """
        # Validate step index
        if step_index < 0 or step_index >= len(
            self.trapping_parameters.excitation_steps
        ):
            step_index = 0

        excitation_step = self.trapping_parameters.excitation_steps[step_index]

        # Calculate start and end time for this excitation step
        start_time_ms = self.trapping_parameters.calculate_step_start_time(step_index)
        end_time_ms = start_time_ms + excitation_step.step_duration_ms

        start_idx = int(np.ceil(start_time_ms / (1000.0 * dt)))
        end_idx = int(np.floor(end_time_ms / (1000.0 * dt)))
        n_expected_samples = max(0, end_idx - start_idx)
        if end_idx > N:
            end_idx = N
        if start_idx > end_idx:
            start_idx = end_idx
        n_samples = end_idx - start_idx

        # Compute sweep fraction to handle truncated waveforms
        sweep_fraction = (
            n_samples / n_expected_samples if n_expected_samples > 0 else 1.0
        )

        # Get frequency values; adjust end value if waveform was truncated
        f_begin = excitation_step.frequency_begin_kHz
        if excitation_step.enable_frequency_sweep:
            ramp_type = getattr(excitation_step, "frequency_ramp_type", "linear")
            if ramp_type == "hyperbolic":
                # tau(t) sweeps linearly from tau1 to tau_end,
                # so f(t) = 1e3 / tau(t) [kHz] — linspace tau directly.
                # tau (µs) = 1000 / f (kHz); adjust tau_end for truncation.
                tau1 = 1000.0 / f_begin
                tau_end = 1000.0 / excitation_step.frequency_end_kHz
                tau_end_actual = tau1 + sweep_fraction * (tau_end - tau1)
                tau = np.linspace(tau1, tau_end_actual, n_samples)
                f_AC = 1e3 / tau  # kHz
            else:
                # Linear ramp; adjust end value if waveform was truncated
                f_end = f_begin + sweep_fraction * (
                    excitation_step.frequency_end_kHz - f_begin
                )
                f_AC = np.linspace(f_begin, f_end, n_samples)
        else:
            f_AC = np.full(n_samples, f_begin)

        # Get RF amplitude values; adjust end value if waveform was truncated
        rf_begin = excitation_step.rf_amplitude_begin_V0p
        if excitation_step.enable_rf_amplitude_sweep:
            rf_end = rf_begin + sweep_fraction * (
                excitation_step.rf_amplitude_end_V0p - rf_begin
            )
            rf_amp = np.linspace(rf_begin, rf_end, n_samples)
        else:
            rf_amp = np.full(n_samples, rf_begin)

        step_time_ms = start_time_ms + (np.arange(n_samples, dtype=float) * dt * 1000.0)

        return (
            calculate_mz_from_rf_and_freq(self._multiplier, rf_amp, f_AC),
            f_AC,
            rf_amp,
            step_time_ms,
            start_idx,
            n_samples,
        )

    def calc_mcs_mz_values(
        self, dt: float, N: int, step_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Map MCS bin starts onto the trap sequence's actual time grid.

        The external trigger is assumed to coincide with sequence time zero.
        Unlike the legacy scope mapping, the first bin can have a nonzero t0.
        """
        step = self.trapping_parameters.excitation_steps[step_index]
        start_ms = self.trapping_parameters.calculate_step_start_time(step_index)
        duration = step.step_duration_ms
        t0_ms = self.t0 * 1000.0
        dt_ms = dt * 1000.0

        def bin_index(time_ms):
            # Avoid excluding a boundary bin due solely to floating-point rounding.
            index = np.ceil(np.nextafter((time_ms - t0_ms) / dt_ms, -np.inf))
            return min(N, max(0, int(index)))

        start = bin_index(start_ms)
        end = bin_index(start_ms + duration)
        if duration <= 0 or end <= start:
            raise ValueError("MCS histogram does not overlap the selected excitation step")
        times = t0_ms + np.arange(start, end, dtype=float) * dt_ms
        fraction = np.clip((times - start_ms) / duration, 0.0, 1.0)

        f_begin = step.frequency_begin_kHz
        if not step.enable_frequency_sweep:
            freq = np.full(len(times), f_begin)
        elif step.frequency_ramp_type == "hyperbolic":
            freq = 1.0 / ((1.0 - fraction) / f_begin
                          + fraction / step.frequency_end_kHz)
        else:
            freq = f_begin + fraction * (step.frequency_end_kHz - f_begin)

        rf_begin = step.rf_amplitude_begin_V0p
        if step.enable_rf_amplitude_sweep:
            rf = rf_begin + fraction * (step.rf_amplitude_end_V0p - rf_begin)
        else:
            rf = np.full(len(times), rf_begin)
        mz = calculate_mz_from_rf_and_freq(self._multiplier, rf, freq)
        return mz, freq, rf, times, start, end - start

    @classmethod
    def from_preprocessed(
        cls,
        source: "WaveformData",
        channels: Dict[str, np.ndarray],
        timestamp=None,
    ) -> "WaveformData":
        """Create a WaveformData from pre-sliced channels, reusing the source m/z data.

        Use this instead of the normal constructor when channels are already sliced
        and sorted (e.g. after averaging or scaling).  Re-running the constructor on
        already-sliced data re-applies ``calc_mz_values``, which computes a
        ``start_idx`` relative to wall-clock time zero; for excitation steps beyond
        the first that offset can exceed the (already short) channel length, resulting
        in an empty m/z array and broken statistics.

        Args:
            source: The WaveformData whose m/z arrays and metadata should be reused.
            channels: Pre-sliced and sorted channel arrays (same shape as source.channels).
            timestamp: Optional override for the timestamp (defaults to source.timestamp).

        Returns:
            A new WaveformData with the given channels but the source's m/z data.
        """
        instance: "WaveformData" = object.__new__(cls)
        instance.t0 = source.t0
        instance.dt = source.dt
        instance.channels = channels
        instance.sample_unit = source.sample_unit
        instance.instrument = source.instrument
        instance.mcs_frame = source.mcs_frame
        instance.timestamp_source = source.timestamp_source
        instance.timestamp = timestamp if timestamp is not None else source.timestamp
        instance.trapping_parameters = source.trapping_parameters
        instance.selected_excitation_step = source.selected_excitation_step
        instance.collector_metadata = source.collector_metadata
        instance.mz = source.mz.copy()
        instance.f_AC_kHz = source.f_AC_kHz.copy()
        instance.rf_amp_V0p = source.rf_amp_V0p.copy()
        instance.time_ms = source.time_ms.copy()
        return instance

    def mz_from_rf_and_freq(self, rf_amp_V0p: float, f_AC_kHz: float) -> float:
        """Calculate m/z from RF amplitude and frequency."""
        return calculate_mz_from_rf_and_freq(self._multiplier, rf_amp_V0p, f_AC_kHz)

    def freq_from_mz_and_rf(self, mz: float, rf_amp_V0p: float) -> float:
        """Calculate frequency from m/z and RF amplitude."""
        return calculate_freq_from_mz_and_rf(self._multiplier, mz, rf_amp_V0p)

    def rf_from_mz_and_freq(self, mz: float, f_AC_kHz: float) -> float:
        """Calculate RF amplitude from m/z and frequency."""
        return calculate_rf_from_mz_and_freq(self._multiplier, mz, f_AC_kHz)
