"""The stage graph and the CLI surface.

These are structural checks, not analysis checks. A stage that depends on one
declared later, or a fingerprint key naming a config section that does not
exist, breaks the pipeline only on the run that happens to hit it -- which is
too late and usually an hour in.
"""

from __future__ import annotations

import dataclasses

import pytest

from codon_demand import __version__
from codon_demand.cli import build_parser
from codon_demand.config import Config
from codon_demand.figures import FIGURES
from codon_demand.pipeline import _FINGERPRINT_KEYS, STAGE_ORDER, STAGES


def test_stage_registry_matches_the_order():
    assert set(STAGES) == set(STAGE_ORDER)
    assert len(STAGE_ORDER) == len(set(STAGE_ORDER))


def test_every_stage_has_fingerprint_keys():
    assert set(_FINGERPRINT_KEYS) == set(STAGE_ORDER)


def test_fingerprint_keys_name_real_config_sections():
    sections = {f.name for f in dataclasses.fields(Config)}
    for stage, keys in _FINGERPRINT_KEYS.items():
        unknown = set(keys) - sections
        assert not unknown, f"stage {stage} names unknown config section(s) {unknown}"


def test_dependencies_come_earlier_in_the_order():
    for index, name in enumerate(STAGE_ORDER):
        for dependency in STAGES[name].needs:
            assert STAGE_ORDER.index(dependency) < index, (
                f"{name} depends on {dependency}, which runs later"
            )


def test_dependencies_are_real_stages():
    for stage in STAGES.values():
        assert set(stage.needs) <= set(STAGES)


def test_each_stage_names_itself():
    for name, stage in STAGES.items():
        assert stage.name == name


def test_downstream_stages_depend_on_the_seed():
    """Changing the seed must invalidate everything that uses randomness."""
    for stage in ("cells", "demand", "cost"):
        assert "statistics" in _FINGERPRINT_KEYS[stage]


def test_only_the_cost_and_figure_stages_depend_on_the_dwell_choice():
    # Demand is computed before dwell times enter, so switching experiment
    # must not force the permutation tests to re-run.
    assert "dwell" not in _FINGERPRINT_KEYS["demand"]
    assert "dwell" in _FINGERPRINT_KEYS["cost"]


def test_reference_stage_is_independent_of_the_experiment():
    """The genome annotation does not change when the cell filters do."""
    assert _FINGERPRINT_KEYS["reference"] == ["reference"]
    assert STAGES["reference"].needs == []


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_parser_exposes_every_command():
    parser = build_parser()
    args = parser.parse_args(["info"])
    assert args.command == "info"


@pytest.mark.parametrize(
    "argv",
    [
        ["fetch"],
        ["fetch", "--force"],
        ["run"],
        ["run", "--to", "demand"],
        ["run", "--force-from", "cells"],
        ["run", "--no-cache"],
        ["figures"],
        ["figures", "--only", "fig1_umap"],
        ["tables"],
        ["info"],
        ["clean"],
        ["clean", "--stage", "cost"],
    ],
)
def test_command_lines_parse(argv):
    build_parser().parse_args(argv)


def test_run_rejects_an_unknown_stage():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--to", "nonsense"])


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_version_is_reported():
    assert __version__.count(".") == 2


def test_figure_registry_is_not_empty():
    assert set(FIGURES) == {"fig1_umap", "fig2_markers", "fig3_demand", "fig4_cost"}


def test_draw_all_rejects_an_unknown_figure():
    from codon_demand.figures import draw_all

    with pytest.raises(ValueError, match="unknown figure"):
        draw_all(Config(), {}, only=["fig9_nonexistent"])
