# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
import pytest

from pixrenderer.schedule import interval_times


def test_released_schedules():
    assert interval_times(4) == pytest.approx([1, 21 / 23, 11 / 15, 1 / 7, 0], abs=1e-6)
    assert interval_times(3) == pytest.approx([1, 11 / 13, 1 / 5, 0], abs=1e-6)
    assert interval_times(4, last_step=0.3) == pytest.approx([1, 23 / 25, 13 / 17, 1 / 3, 0], abs=1e-6)
