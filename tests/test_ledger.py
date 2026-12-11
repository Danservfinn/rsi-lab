import json

import pytest

from rsi_lab.ledger.integrity import ProtocolMismatch, check_sealed, protocol_hash, seal
from rsi_lab.ledger.ledger import Ledger


def test_append_and_verify_chain_across_rounds(tmp_path):
    led = Ledger(tmp_path)
    led.append("run_start", arm="main")
    led.set_round(1)
    for i in range(3):
        led.append("attempt", i=i, text="x" * i)
    led.set_round(2)
    led.append("round_end")
    ok, n, err = led.verify()
    assert ok and n == 5, err
    assert [r["type"] for r in led.records()] == ["run_start", "attempt", "attempt", "attempt", "round_end"]
    assert len(list((tmp_path / "ledger").glob("round-*.jsonl"))) == 3


def test_reopening_continues_the_chain(tmp_path):
    a = Ledger(tmp_path)
    a.append("run_start")
    last = a.last_hash
    b = Ledger(tmp_path)
    assert b.last_hash == last
    b.append("note")
    assert b.verify()[0]


def test_tampering_is_detected(tmp_path):
    led = Ledger(tmp_path)
    for i in range(3):
        led.append("attempt", i=i)
    f = next((tmp_path / "ledger").glob("*.jsonl"))
    lines = f.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["i"] = 99
    lines[1] = json.dumps(rec)
    f.write_text("\n".join(lines) + "\n")
    ok, _, err = Ledger(tmp_path).verify()
    assert not ok and "hash" in err


def test_deleting_a_record_is_detected(tmp_path):
    led = Ledger(tmp_path)
    for i in range(3):
        led.append("attempt", i=i)
    f = next((tmp_path / "ledger").glob("*.jsonl"))
    lines = f.read_text().splitlines()
    f.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert not Ledger(tmp_path).verify()[0]


def test_seal_and_deviation_flow(tmp_path):
    proto = tmp_path / "prereg.yaml"
    proto.write_text("status: draft\n")
    files = [proto]
    led = Ledger(tmp_path / "run")
    h = protocol_hash(files, extra={"executor": "abc"})
    seal(led, h)
    check_sealed(led, protocol_hash(files, extra={"executor": "abc"}))
    proto.write_text("status: changed\n")
    changed = protocol_hash(files, extra={"executor": "abc"})
    with pytest.raises(ProtocolMismatch):
        check_sealed(led, changed)
    led.append("deviation", reason="fixed typo in prereg", new_protocol_hash=changed)
    check_sealed(led, changed)


def test_check_sealed_requires_a_seal(tmp_path):
    with pytest.raises(ProtocolMismatch):
        check_sealed(Ledger(tmp_path), "deadbeef")


def test_append_refuses_reserved_keys(tmp_path):
    led = Ledger(tmp_path)
    for key in ("hash", "prev_hash", "seq", "ts", "round"):
        with pytest.raises(ValueError, match=key):
            led.append("checkpoint", **{key: "x"})
    assert list(led.records()) == []
