"""Tests for the inner cell mass (ICM) data model."""

import numpy as np
import pytest

from embryobiopsy3d.lineage_simulator import Cell, ICMConfig, build_embryo


def test_cell_icm_flags_default_false():
    cell = Cell()
    assert cell.is_icm is False
    assert cell.is_icm_progenitor is False
    assert "icm=False" in repr(cell)


def test_embryo_without_icm_has_empty_icm_fields():
    embryo = build_embryo(generations=3, meio_rate=0.0, mito_rate=0.0, seed=1)
    assert embryo.icm_config is None
    assert embryo.icm_center is None
    assert embryo.icm_location_leaf is None
    assert embryo.icm_leaves == []
    assert embryo.icm_progenitors == []
    assert len(embryo.leaves) == 2**3


def test_embryo_icm_lists_are_not_shared_between_instances():
    a = build_embryo(generations=2, meio_rate=0.0, mito_rate=0.0, seed=1)
    b = build_embryo(generations=2, meio_rate=0.0, mito_rate=0.0, seed=1)
    a.icm_leaves.append(a.leaves[0])
    assert b.icm_leaves == []


def test_icm_config_sorts_waves_and_normalizes_center():
    config = ICMConfig(waves={4: 4, 3: 3}, center=[0.0, 0.0, 2.0])
    assert list(config.waves.items()) == [(3, 3), (4, 4)]
    np.testing.assert_allclose(config.center, [0.0, 0.0, 1.0])


def test_icm_config_center_defaults_to_none():
    assert ICMConfig(waves={3: 2}).center is None


@pytest.mark.parametrize(
    "waves",
    [{1: 2}, {0: 1}, {3: -1}, {3: 1.5}, {2.5: 1}],
)
def test_icm_config_rejects_invalid_waves(waves):
    with pytest.raises(ValueError):
        ICMConfig(waves=waves)


@pytest.mark.parametrize(
    "center",
    [[0.0, 0.0, 0.0], [1.0, 0.0], [np.nan, 0.0, 1.0], [np.inf, 0.0, 0.0]],
)
def test_icm_config_rejects_invalid_center(center):
    with pytest.raises(ValueError):
        ICMConfig(waves={3: 1}, center=center)


def test_icm_config_check_generations():
    config = ICMConfig(waves={3: 3, 4: 4})
    config.check_generations(8)  # fine: both waves divide within 8 rounds
    with pytest.raises(ValueError, match=r"\[4\]"):
        config.check_generations(4)
