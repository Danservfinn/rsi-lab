import pytest

from rsi_lab.tasks.literals import LiteralError, canon_str, parse_args_text, safe_literal


def test_safe_literal_parses_plain_literals():
    assert safe_literal("[1, (2, 'a'), {3: None}]") == [1, (2, "a"), {3: None}]
    assert safe_literal("set()") == set()


@pytest.mark.parametrize("text", [
    "__import__('os').system('x')", "f(1)", "[1, 2", "a", "lambda: 1", "1 if True else 2",
    "0x" + "f" * 3600,          # giant hex int bypasses the decimal digit limit
    "[" * 80 + "]" * 80,        # too deep
    "'x'" + " " * 5000,         # too long
    "1j", "float('nan')",
])
def test_safe_literal_rejects_unsafe_or_oversized(text):
    with pytest.raises(LiteralError):
        safe_literal(text)


def test_canonical_is_type_strict():
    assert canon_str(1) != canon_str(True)
    assert canon_str([1, 2]) != canon_str((1, 2))
    assert canon_str({1}) != canon_str({True}) or {1} != {True}  # sets collapse at parse time
    assert canon_str(safe_literal("{1}")) != canon_str(safe_literal("{True}"))
    assert canon_str(-0.0) != canon_str(0.0)


def test_canonical_ignores_set_and_dict_order():
    assert canon_str({"b", "a", "c"}) == canon_str({"c", "b", "a"})
    assert canon_str({"x": 1, "y": 2}) == canon_str({"y": 2, "x": 1})
    assert canon_str({(1, "a"), (2, "b")}) == canon_str({(2, "b"), (1, "a")})


def test_canonical_rejects_nonfinite_and_complex():
    for bad in (float("inf"), float("nan"), 1j, object(), frozenset([1])):
        with pytest.raises(LiteralError):
            canon_str(bad)


def test_parse_args_text_matches_call_syntax():
    assert parse_args_text("(1, ), (1, ), (1, 2)") == ((1,), (1,), (1, 2))
    assert parse_args_text("'John', {'age': 20}") == ("John", {"age": 20})
    for bad in ["1), (2", "x", "1, y=2", "*[1]", "", "__import__('os')"]:
        with pytest.raises(LiteralError):
            parse_args_text(bad)
