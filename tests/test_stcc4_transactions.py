import errno
import importlib
import sys
from types import SimpleNamespace

import pytest

from src.sensors.stcc4 import STCC4Reader
from src.sensors.stcc4_protocol import crc8_word


def frame(status=0):
    return b"".join(
        word.to_bytes(2, "big") + bytes([crc8_word(word)])
        for word in (620, 26000, 31000, status)
    )


class Message:
    def __init__(self, operation, address, value):
        self.operation, self.address, self.value = operation, address, value
        self.payload = b""

    def __bytes__(self):
        return self.payload


@pytest.fixture
def hardware(monkeypatch):
    def make(outcomes):
        events = []
        replies = iter(outcomes)

        def transfer(msg):
            events.append((msg.operation, msg.address, msg.value))
            if msg.operation == "read":
                value = next(replies)
                if isinstance(value, Exception):
                    raise value
                msg.payload = value

        fake = SimpleNamespace(i2c_msg=SimpleNamespace(
            write=lambda addr, payload: Message("write", addr, payload),
            read=lambda addr, count: Message("read", addr, count),
        ))
        monkeypatch.setitem(sys.modules, "smbus2", fake)
        vendor = importlib.import_module("src.sensors.vendor.DFRobot_STCC4")
        monkeypatch.setattr(vendor, "smbus2", fake)
        monkeypatch.setattr(vendor.time, "sleep", lambda delay: events.append(("sleep", delay)))
        driver = vendor.DFRobot_STCC4_I2C.__new__(vendor.DFRobot_STCC4_I2C)
        driver._device_addr = 0x64
        driver._bus = SimpleNamespace(i2c_rdwr=transfer)
        return STCC4Reader(driver=driver), events
    return make


def test_continuous_commands_and_read_execute_as_raw_i2c(hardware):
    reader, events = hardware([frame()])
    assert reader.read().co2_ppm == 620
    reader.close()
    assert events == [
        ("write", 0x64, b"\x21\x8b"), ("sleep", 1),
        ("write", 0x64, b"\xec\x05"), ("sleep", 0.001),
        ("read", 0x64, 12),
        ("write", 0x64, b"\x3f\x86"), ("sleep", 1.2),
    ]


def test_ambiguous_nack_retries_read_only_and_counts_recovery(hardware):
    reader, events = hardware([OSError(121, "remote I/O"), frame()])
    assert reader.read().valid
    assert events[-4:] == [("sleep", 0.001), ("read", 0x64, 12), ("sleep", 0.15), ("read", 0x64, 12)]
    d = reader.diagnostics
    assert d["read_attempts"] == 2 and d["successful_reads"] == 1
    assert d["retry_attempts"] == d["recovered_cycles"] == d["read_nack_or_remote_io"] == d["unknown_errors"] == 1
    assert d["data_not_ready"] == d["i2c_transport_errors"] == d["crc_errors"] == d["final_failed_cycles"] == 0


@pytest.mark.parametrize(("failure", "counter"), [
    (OSError(errno.EIO, "bus"), "i2c_transport_errors"),
    (frame()[:-1] + bytes([frame()[-1] ^ 1]), "crc_errors"),
    (b"", "short_responses"),
])
def test_classified_failures_do_not_reuse_a_previous_read(hardware, failure, counter):
    reader, _ = hardware([frame(), failure, failure])
    assert reader.read().valid
    with pytest.raises(TimeoutError, match="not available after retries"):
        reader.read()
    d = reader.diagnostics
    assert d[counter] == 2
    assert d["successful_reads"] == d["final_failed_cycles"] == d["retry_attempts"] == 1
    assert d["read_attempts"] == 3 and d["recovered_cycles"] == 0


def test_crc_valid_testing_status_is_retained_but_invalid(hardware):
    reader, events = hardware([frame(2)])
    reading = reader.read()
    assert not reading.valid and reading.co2_status == 2
    assert reader.diagnostics["invalid_sensor_status"] == 1
    assert reader.diagnostics["successful_reads"] == reader.diagnostics["final_failed_cycles"] == 1
    assert reader.diagnostics["crc_errors"] == 0
    assert ("sleep", 0.15) not in events
