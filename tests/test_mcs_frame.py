from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
import struct
import zlib

import numpy as np
import pytest

from ms_viewer.data_model import PayloadParseError
from ms_viewer.exporter import export_waveform_to_csv
from ms_viewer.mcs_frame import decode_mcs_frame
from ms_viewer.mqtt_client import MqttClient
from ms_viewer.trapping_parameters import TrapControls, ExcitationStep
from ms_viewer.waveform_averaging import average_latest_batch
from ms_viewer.state_manager import load_state, save_state


def make_frame(*, delay=200_000, passes=1, config=0, values=None):
    if values is None:
        values = [10, 100, 20, 200, 30, 300, 40, 4_294_967_295]
    data = struct.pack("<8I", *values)
    # Independent byte offsets from interface/histogram-frame.md.
    header = bytearray(80)
    struct.pack_into("<4sHHIIQ", header, 0, b"MCS1", 80, 0x0200, 7, 4, 100_000)
    struct.pack_into("<10I", header, 24, passes, 2, 100_000_000, 0xC00,
                     config, 0x78, 0, len(data), zlib.crc32(data), 2)
    struct.pack_into("<QII", header, 64, delay, 9, 0)
    return bytes(header) + data


def trap_settings():
    trap = TrapControls()
    trap.basic_controls.injection_duration_ms = 1
    trap.excitation_steps = [
        ExcitationStep(step_duration_ms=1, step_active=False),
        ExcitationStep(step_duration_ms=8, enable_frequency_sweep=True,
                       frequency_begin_kHz=100, frequency_end_kHz=20,
                       rf_amplitude_begin_V0p=100),
    ]
    return trap


def test_decode_dual_counts_and_absolute_time():
    frame = decode_mcs_frame(make_frame())
    received_at = datetime(2026, 12, 22, tzinfo=timezone.utc)
    wave = frame.to_waveform(trap_settings(), 1, timestamp=received_at)
    assert frame.sequence == 7
    assert frame.dt == pytest.approx(.001)
    assert frame.t0 == pytest.approx(.002)
    assert wave.timestamp == received_at
    assert wave.timestamp_source == "mqtt_receive"
    assert wave.sample_unit == "counts"
    assert wave.instrument == "mcs"
    np.testing.assert_array_equal(wave.channels["MCS A"], [10, 20, 30, 40])
    np.testing.assert_array_equal(wave.channels["MCS B"], [100, 200, 300, 4_294_967_295])
    np.testing.assert_allclose(wave.time_ms, [2, 3, 4, 5])
    np.testing.assert_allclose(wave.f_AC_kHz, [100, 90, 80, 70])


def test_late_trigger_uses_actual_sweep_fraction_and_sorting():
    trap = trap_settings()
    step = trap.excitation_steps[1]
    step.frequency_begin_kHz, step.frequency_end_kHz = 20, 100
    step.frequency_ramp_type = "hyperbolic"
    wave = decode_mcs_frame(make_frame(delay=400_000)).to_waveform(trap, 1)
    np.testing.assert_allclose(wave.time_ms, [7, 6, 5, 4])
    np.testing.assert_array_equal(wave.channels["MCS A"], [40, 30, 20, 10])
    np.testing.assert_allclose(wave.f_AC_kHz, 1 / (
        (1 - (wave.time_ms - 2)/8)/20 + ((wave.time_ms - 2)/8)/100
    ))


def test_crop_and_no_overlap():
    trap = trap_settings()
    wave = decode_mcs_frame(make_frame(delay=0)).to_waveform(trap, 1)
    np.testing.assert_allclose(wave.time_ms, [2, 3])
    np.testing.assert_array_equal(wave.channels["MCS A"], [30, 40])
    with pytest.raises(ValueError, match="does not overlap"):
        decode_mcs_frame(make_frame(delay=1_000_000)).to_waveform(trap, 1)


@pytest.mark.parametrize("offset,fmt,value", [
    (0, "<4s", b"WAVE"), (4, "<H", 64), (6, "<H", 0x0100),
    (12, "<I", 3), (12, "<I", 31_457_281),
    (16, "<Q", 0), (32, "<I", 0), (48, "<I", 1),
    (52, "<I", 24), (56, "<I", 0), (60, "<I", 1),
])
def test_bad_header(offset, fmt, value):
    data = bytearray(make_frame())
    struct.pack_into(fmt, data, offset, value)
    with pytest.raises(PayloadParseError):
        decode_mcs_frame(bytes(data))


@pytest.mark.parametrize("payload", [b"", make_frame()[:-1], make_frame()+b"\x00",
                                     make_frame()[:-1]+b"\x00"])
def test_bad_payload(payload):
    with pytest.raises(PayloadParseError):
        decode_mcs_frame(payload)


def test_mqtt_mcs_routing_forwarding_and_missing_calibration():
    client = MqttClient()
    client.set_config("localhost", 1883, "mcs/mcs01/data", "trap", "collector",
                      "out", instrument="mcs")
    transport = Mock()
    transport.subscribe.return_value = (0, 1)
    client._client = transport
    client._on_connect(transport, None, {}, 0)
    assert [call.args[0] for call in transport.subscribe.call_args_list] == [
        "mcs/mcs01/data", "trap", "collector"
    ]
    forward, waves, errors = [], [], []
    client.waveform_for_forwarding.connect(lambda data, units: forward.append((data, units)))
    client.waveform_received.connect(waves.append)
    client.error_occurred.connect(errors.append)
    payload = make_frame()

    def receive(topic, data):
        client._on_message(transport, None, SimpleNamespace(topic=topic, payload=data))

    receive("lqt/picoscope/waveform", payload)
    assert not forward
    receive(client.input_topic, payload)
    assert forward == [(payload, {"sample_unit": "counts"})]
    assert not waves
    client.trapping_parameters = trap_settings()
    client.selected_excitation_step = 1
    before = datetime.now(timezone.utc)
    receive(client.input_topic, payload)
    assert before <= waves[0].timestamp <= datetime.now(timezone.utc)
    receive(client.input_topic, payload[:-1])
    assert len(errors) == 1
    assert len(forward) == 2
    assert len(waves) == 1


def test_average_does_not_mix_pass_counts():
    trap = trap_settings()
    a = decode_mcs_frame(make_frame()).to_waveform(trap, 1)
    b = decode_mcs_frame(make_frame(passes=2)).to_waveform(trap, 1)
    c = decode_mcs_frame(make_frame(passes=2)).to_waveform(trap, 1)
    result, count = average_latest_batch([a, b, c])
    assert count == 2
    assert result.sample_unit == "counts"
    assert result.instrument == "mcs"
    assert result.mcs_frame.pass_count == 2


def test_state_backward_compatibility_and_csv(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("mqtt:\n  input_topic: custom/scope\n")
    state = load_state(str(path))
    assert state["mqtt"]["instrument"] == "picoscope"
    assert state["mqtt"]["mcs_input_topic"] == "mcs/mcs01/data"
    state["mqtt"]["instrument"] = "mcs"
    assert save_state(str(path), state)
    assert load_state(str(path))["mqtt"]["instrument"] == "mcs"
    assert load_state(str(path))["mqtt"]["input_topic"] == "custom/scope"
    wave = decode_mcs_frame(make_frame()).to_waveform(trap_settings(), 1)
    csv_path = tmp_path / "mcs.csv"
    assert export_waveform_to_csv(str(csv_path), wave)
    contents = csv_path.read_text()
    assert "# Sample unit: counts" in contents
    assert "# Timestamp source: mqtt_receive" in contents
    assert "# Pass count: 1" in contents
    assert "mz,MCS A,MCS B" in contents
    assert "4294967295" in contents


def test_gui_switches_sources_and_clears_previous_data(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    from ms_viewer.gui import MainWindow, MqttConfigDialog

    app = QApplication.instance() or QApplication([])
    client = MqttClient()
    monkeypatch.setattr(client, "connect", Mock())
    path = str(tmp_path / "source.yaml")
    window = MainWindow(client, path)
    dialog = MqttConfigDialog(window)
    try:
        assert window.instrument_input.currentData() == "picoscope"
        window.input_topic_input.setText("custom/scope")
        window.instrument_input.setCurrentIndex(1)
        window.mcs_input_topic_input.setText("mcs/demo/data")
        assert window.mcs_input_topic_input.isEnabled()
        assert not window.input_topic_input.isEnabled()
        window.apply_mqtt_config()
        assert client.instrument == "mcs"
        assert client.input_topic == "mcs/demo/data"
        assert "Multichannel Scaler" in window.instrument_label.text()

        trap = trap_settings()
        client.trapping_parameters = trap
        window.on_trapping_parameters_received(trap)
        frame = decode_mcs_frame(make_frame())
        wave = frame.to_waveform(trap, 1)
        window.on_waveform_received(wave)
        assert window.current_waveform is wave
        assert set(window.plot_curves) == {"MCS A", "MCS B"}
        assert window.plot_widget.getAxis("left").labelUnits == "counts"
        assert window.export_csv_btn.isEnabled()

        monkeypatch.setattr(client, "is_connected", lambda: True)
        monkeypatch.setattr(client, "publish", Mock())
        window.republish_waveform()
        client.publish.assert_called_once_with(
            client.output_topic, frame.payload, units={"sample_unit": "counts"}
        )
        window.disconnect_mqtt()
        window.instrument_input.setCurrentIndex(0)
        window.apply_mqtt_config()
        assert client.instrument == "picoscope"
        assert client.input_topic == "custom/scope"
        assert not window.plot_curves
        assert window.current_waveform is None
        assert not window.republish_btn.isEnabled()
        window.on_waveform_received(wave)  # late frame from the old source
        assert window.current_waveform is None
        assert load_state(path)["mqtt"]["mcs_input_topic"] == "mcs/demo/data"
    finally:
        dialog.close()
        window.close()
        app.processEvents()
