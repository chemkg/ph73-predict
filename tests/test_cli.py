"""CLI tests."""

from typer.testing import CliRunner

from ph73_predict.cli import app

runner = CliRunner()


def test_predict():
    r = runner.invoke(app, ["predict", "NCC(O)=O", "CC(O)=O"])
    assert r.exit_code == 0, r.output
    assert "NCC(O)=O\t[NH3+]CC(=O)[O-]" in r.output
    assert "CC(O)=O\tCC(=O)[O-]" in r.output


def test_predict_other_predictor():
    r = runner.invoke(app, ["predict", "--predictor", "identity", "CC(O)=O"])
    assert r.exit_code == 0
    assert r.output.strip().endswith("CC(=O)O")


def test_predictors():
    r = runner.invoke(app, ["predictors"])
    assert "rhea_fitted" in r.output and "dimorphite" in r.output


def test_show_config():
    r = runner.invoke(app, ["show-config"])
    assert "reaction_invariance" in r.output


def test_score_on_fixture(cfg, tmp_path):
    conf = tmp_path / "test.yaml"
    conf.write_text(f"data_dir: {cfg.data_dir}\nprocesses: 1\nbootstrap: {{n: 50, seed: 0}}\n")
    r = runner.invoke(app, ["score", "default", "--config", str(conf), "--split", "dev",
                            "--scorer", "rhea_mapping", "--scorer", "reaction_invariance"])
    assert r.exit_code == 0, r.output
    assert "rhea_mapping" in r.output and "combined" in r.output
    assert "(ChemAxon-derived)" in r.output


def test_sealed_needs_unseal(cfg, tmp_path):
    conf = tmp_path / "test.yaml"
    conf.write_text(f"data_dir: {cfg.data_dir}\nprocesses: 1\n")
    r = runner.invoke(app, ["score", "default", "--config", str(conf), "--split", "sealed",
                            "--scorer", "rhea_mapping"])
    assert r.exit_code != 0
    assert "unseal" in str(r.exception)


def test_hillclimb_compare(cfg, tmp_path):
    conf = tmp_path / "test.yaml"
    conf.write_text(f"data_dir: {cfg.data_dir}\nprocesses: 1\nbootstrap: {{n: 50, seed: 0}}\n")
    r = runner.invoke(app, ["hillclimb", "compare", "default", "identity", "--config", str(conf),
                            "--split", "all", "--unseal", "--scorer", "rhea_mapping", "--scorer", "reaction_breakage"])
    assert r.exit_code == 0, r.output
    assert "combined" in r.output
