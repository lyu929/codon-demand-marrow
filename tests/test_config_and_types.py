"""Config loading and cell type validation.

Both exist to turn a silent mistake into a loud one. A misspelled config key
would otherwise be ignored and the default used; a cell type missing from the
group lists would quietly drop out of the headline comparison.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from codon_demand.cells.types import OTHER, build_cell_types
from codon_demand.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


# --------------------------------------------------------------------------
# The shipped config
# --------------------------------------------------------------------------


def test_default_config_loads_and_validates():
    config = load_config(DEFAULT_CONFIG)
    assert isinstance(config, Config)
    config.validate()


def test_default_config_names_fifteen_cell_types():
    config = load_config(DEFAULT_CONFIG)
    assert len(config.cell_types.short_names) == 15


def test_default_config_groups_cover_every_named_type():
    """A type outside every group would vanish from the group comparison."""
    types = load_config(DEFAULT_CONFIG).cell_types
    named = set(types.short_names.values())
    grouped = {name for members in types.groups.values() for name in members}
    assert named == grouped


def test_default_config_colours_every_named_type():
    types = load_config(DEFAULT_CONFIG).cell_types
    assert set(types.colors) == set(types.short_names.values())


def test_default_config_figure_row_order_is_a_permutation():
    types = load_config(DEFAULT_CONFIG).cell_types
    assert sorted(types.figure_row_order) == sorted(types.short_names.values())


def test_default_config_group_colours_cover_every_group():
    types = load_config(DEFAULT_CONFIG).cell_types
    assert set(types.group_colors) == set(types.groups)


def test_default_config_watch_types_are_real_types():
    types = load_config(DEFAULT_CONFIG).cell_types
    assert set(types.watch_types) <= set(types.short_names.values())


def test_default_config_paths_are_path_objects():
    paths = load_config(DEFAULT_CONFIG).paths
    assert all(isinstance(p, Path) for p in paths.all())


# --------------------------------------------------------------------------
# Rejecting bad config
# --------------------------------------------------------------------------


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_unknown_section_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown config section"):
        load_config(_write(tmp_path, {"nonsense": {}}))


def test_misspelled_key_is_rejected(tmp_path):
    """Silently defaulting a typo is how a run quietly uses the wrong seed."""
    with pytest.raises(ValueError, match="no setting"):
        load_config(_write(tmp_path, {"statistics": {"n_shuffels": 10}}))


def test_zero_shuffles_is_rejected(tmp_path):
    base = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base["statistics"]["n_shuffles"] = 0
    with pytest.raises(ValueError, match="n_shuffles"):
        load_config(_write(tmp_path, base))


def test_genes_removed_must_include_the_baseline(tmp_path):
    base = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base["statistics"]["genes_removed"] = [50, 100]
    with pytest.raises(ValueError, match="must include 0"):
        load_config(_write(tmp_path, base))


def test_bad_dwell_site_is_rejected(tmp_path):
    base = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base["dwell"]["site"] = "X"
    with pytest.raises(ValueError, match="E, P or A"):
        load_config(_write(tmp_path, base))


def test_missing_comparison_group_is_rejected(tmp_path):
    base = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base["cell_types"]["slow_group"] = "nonexistent"
    with pytest.raises(ValueError, match="no group"):
        load_config(_write(tmp_path, base))


def test_group_naming_an_unknown_type_is_rejected(tmp_path):
    base = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base["cell_types"]["groups"]["progenitor"].append("Not A Real Type")
    with pytest.raises(ValueError, match="no label maps to"):
        load_config(_write(tmp_path, base))


def test_out_of_range_match_rate_is_rejected(tmp_path):
    base = yaml.safe_load(DEFAULT_CONFIG.read_text())
    base["reference"]["min_match_rate"] = 1.5
    with pytest.raises(ValueError, match="min_match_rate"):
        load_config(_write(tmp_path, base))


# --------------------------------------------------------------------------
# Cell type selection
# --------------------------------------------------------------------------


@pytest.fixture
def label():
    return np.array(["big"] * 60 + ["medium"] * 55 + ["tiny"] * 3)


def test_small_types_are_excluded_but_named_other(label):
    types = build_cell_types(
        label,
        short_names={"big": "Big", "medium": "Medium", "tiny": "Tiny"},
        groups={"a": ["Big"], "b": ["Medium"]},
        min_cells=50,
    )
    assert types.labels == ["big", "medium"]
    assert types.names == ["Big", "Medium"]
    short = types.short_labels(label)
    assert set(short) == {"Big", "Medium", OTHER}
    assert (short == OTHER).sum() == 3


def test_a_large_type_missing_from_the_name_table_raises(label):
    """A big type with no display name would disappear without a word."""
    with pytest.raises(ValueError, match="missing from the config name table"):
        build_cell_types(
            label,
            short_names={"big": "Big"},
            groups={"a": ["Big"]},
            min_cells=50,
        )


def test_a_name_for_a_type_absent_from_the_data_raises(label):
    with pytest.raises(ValueError, match="not in the data"):
        build_cell_types(
            label,
            short_names={
                "big": "Big",
                "medium": "Medium",
                "tiny": "Tiny",
                "ghost": "Ghost",
            },
            groups={"a": ["Big"], "b": ["Medium"]},
            min_cells=50,
        )


def test_a_type_in_two_groups_raises(label):
    with pytest.raises(ValueError, match="two groups"):
        build_cell_types(
            label,
            short_names={"big": "Big", "medium": "Medium", "tiny": "Tiny"},
            groups={"a": ["Big", "Medium"], "b": ["Medium"]},
            min_cells=50,
        )


def test_an_ungrouped_selected_type_raises(label):
    with pytest.raises(ValueError, match="selected but ungrouped"):
        build_cell_types(
            label,
            short_names={"big": "Big", "medium": "Medium", "tiny": "Tiny"},
            groups={"a": ["Big"]},
            min_cells=50,
        )


def test_ordered_names_follow_group_order(label):
    types = build_cell_types(
        label,
        short_names={"big": "Big", "medium": "Medium", "tiny": "Tiny"},
        groups={"second": ["Medium"], "first": ["Big"]},
        min_cells=50,
    )
    # Group insertion order decides, not the name table order.
    assert types.ordered_names == ["Medium", "Big"]


def test_label_and_short_name_lookups_round_trip(label):
    types = build_cell_types(
        label,
        short_names={"big": "Big", "medium": "Medium", "tiny": "Tiny"},
        groups={"a": ["Big"], "b": ["Medium"]},
        min_cells=50,
    )
    assert types.short_of["big"] == "Big"
    assert types.label_of["Big"] == "big"
    assert types.group_of["Medium"] == "b"
    assert types.group_members("a") == ["Big"]
    assert len(types) == 2
