"""Groundwork for x87/MMX: transport encoding and curated value pools."""
from __future__ import annotations

from generator import make_test_cases as m


def test_mmx_pool_exercises_lane_boundaries() -> None:
    # A packed-byte saturation bug is only observable when a lane sits on its
    # own signed limit, which the previous f80-derived values never did.
    assert 0x7F7F7F7F7F7F7F7F in m.MMX_VALUES
    assert 0x8080808080808080 in m.MMX_VALUES
    for value in m.MMX_VALUES:
        assert 0 <= value <= m.MASK64
    assert len(set(m.MMX_VALUES)) == len(m.MMX_VALUES)


def test_x87_pool_covers_the_exceptional_classes() -> None:
    for value in (
        m.X87_POS_ZERO,
        m.X87_NEG_ZERO,
        m.X87_DENORMAL,
        m.X87_POS_INF,
        m.X87_NEG_INF,
        m.X87_QUIET_NAN,
        m.X87_SIGNALING_NAN,
        m.X87_INDEFINITE,
    ):
        assert value in m.X87_F80_VALUES
    assert len(set(m.X87_F80_VALUES)) == len(m.X87_F80_VALUES)
    for value in m.X87_F80_VALUES:
        assert 0 <= value < (1 << 80)


def test_x87_control_pool_spans_rounding_and_precision() -> None:
    rounding = {value & 0x0C00 for value in m.X87_CONTROL_VALUES}
    precision = {value & 0x0300 for value in m.X87_CONTROL_VALUES}
    assert rounding == {0x0000, 0x0400, 0x0800, 0x0C00}
    assert precision == {0x0000, 0x0200, 0x0300}


def test_x87_status_pool_presets_the_condition_codes() -> None:
    # A lift that fails to overwrite C0..C3 must not pass on a zeroed field.
    assert any(value & 0x4700 for value in m.X87_STATUS_VALUES)
    assert {(value >> 11) & 7 for value in m.X87_STATUS_VALUES} >= {0, 1, 3, 7}
