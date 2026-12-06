"""Tests for the click CLI."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from gsim.cli import cli
from gsim.config import CALCULATIONS, load_config

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        f"""
        [hamiltonian]
        n = 4
        [output]
        dir = "{tmp_path / 'plots'}"
        dpi = 20
        [band_structure]
        samples = 5
        """
    )
    return path


def invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def pngs(folder):
    return sorted(p.name for p in Path(folder).rglob("*.png"))


def test_help_lists_commands():
    result = invoke("--help")
    assert result.exit_code == 0
    for name in ["run", "check", "matrix", *(n.replace("_", "-") for n in CALCULATIONS)]:
        assert name in result.output


def test_run_writes_plots_and_config(config, tmp_path):
    result = invoke("run", config)
    assert result.exit_code == 0, result.output
    assert pngs(tmp_path / "plots") == ["band_structure_Bx0.00_no_disorder.png"]
    assert "Wrote 1 plot(s)" in result.output
    (saved,) = (tmp_path / "plots" / "configs").iterdir()
    assert load_config(saved).hamiltonian.n == 4


def test_run_set_overrides(config, tmp_path):
    result = invoke(
        "run", config, "--set", "hamiltonian.n=3", "--set", "sweep.bx=[0, 20]"
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "plots" / "n_3_no_bernal").is_dir()
    assert len(pngs(tmp_path / "plots")) == 2


def test_run_out_replaces_output_dir(config, tmp_path):
    result = invoke("run", config, "--out", tmp_path / "elsewhere")
    assert result.exit_code == 0, result.output
    assert pngs(tmp_path / "elsewhere") == ["band_structure_Bx0.00_no_disorder.png"]
    assert not (tmp_path / "plots").exists()


def test_run_only(config, tmp_path):
    result = invoke("run", config, "--set", "prob_edge={}", "--only", "prob-edge")
    assert result.exit_code == 0, result.output
    assert pngs(tmp_path / "plots") == ["prob_dist_Bx0.00.png"]


def test_run_only_missing_table(config):
    result = invoke("run", config, "--only", "dos")
    assert result.exit_code == 1
    assert "no [dos] table" in result.output


def test_run_only_unknown_choice(config):
    result = invoke("run", config, "--only", "bands")
    assert result.exit_code == 2
    assert "Invalid value for '--only'" in result.output


def test_single_calculation_command_enables_its_table(config, tmp_path):
    # run.toml has no [prob_edge]; the prob-edge command uses its defaults.
    result = invoke("prob-edge", config)
    assert result.exit_code == 0, result.output
    assert pngs(tmp_path / "plots") == ["prob_dist_Bx0.00.png"]


def test_single_calculation_command_ignores_other_tables(config, tmp_path):
    result = invoke("prob-edge", config)
    assert "band_structure" not in result.output
    assert not (tmp_path / "plots" / "n_4_no_bernal" / "band_structure").exists()


def test_config_errors_are_reported(config):
    result = invoke("run", config, "--set", "hamiltonian.n=bad")
    assert result.exit_code == 1
    assert "Error: hamiltonian.n: expected an integer, got str 'bad'" in result.output


def test_missing_config_file(tmp_path):
    result = invoke("run", tmp_path / "nope.toml")
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_check_prints_resolved_config(config):
    result = invoke("check", config, "--set", "sweep.bx=[0, \"soliton_threshold\"]")
    assert result.exit_code == 0, result.output
    assert "[hamiltonian]\nn = 4" in result.output
    assert "# calculations: band_structure" in result.output
    assert "# B_x values (T): 0.00, " in result.output
    assert "# soliton_threshold:" in result.output


def test_check_does_not_write(config, tmp_path):
    invoke("check", config)
    assert not (tmp_path / "plots").exists()


def test_matrix_prints_hamiltonian(config):
    result = invoke("matrix", config, "--set", "hamiltonian.n=2")
    assert result.exit_code == 0, result.output
    assert result.output.count("[") == 5  # 4 x 4 matrix
    assert "0.381" in result.output


@pytest.mark.parametrize(
    "path", sorted(CONFIGS.rglob("*.toml")), ids=lambda p: p.relative_to(CONFIGS).as_posix()
)
def test_shipped_configs_are_valid(path):
    result = invoke("check", path)
    assert result.exit_code == 0, result.output


def test_run_several_configs(config, tmp_path):
    second = tmp_path / "second.toml"
    second.write_text(config.read_text().replace("n = 4", "n = 3"))
    result = invoke("run", config, second)
    assert result.exit_code == 0, result.output
    assert f"== {config}" in result.output and f"== {second}" in result.output
    assert (tmp_path / "plots" / "n_4_no_bernal").is_dir()
    assert (tmp_path / "plots" / "n_3_no_bernal").is_dir()


def test_run_several_configs_validates_all_first(config, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("[hamiltonian]\nn = 0\n")
    result = invoke("run", config, bad)
    assert result.exit_code == 1
    assert not (tmp_path / "plots").exists()  # nothing ran


def test_run_needs_a_config():
    assert invoke("run").exit_code == 2


def test_version():
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_gui_help():
    result = CliRunner().invoke(cli, ["gui", "--help"])
    assert result.exit_code == 0
    assert "streamlit run" in result.output
