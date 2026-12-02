import pytest

from calogen.eval.config import EvalConfig


def test_from_yaml_roundtrip(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text(
        "truth: /t.h5\n"
        "generators:\n"
        "  - {label: CaloINN, path: /g.h5}\n"
        "binning_xml: configs/binning_lemurs_fcceeallegro.xml\n"
        "max_events: 1000\n"
    )
    cfg = EvalConfig.from_yaml(str(y))
    assert cfg.truth == "/t.h5"
    assert cfg.particle == "photon"
    assert cfg.max_events == 1000
    assert cfg.generators == [{"label": "CaloINN", "path": "/g.h5"}]
    assert cfg.to_dict()["out_dir"] == "eval_out"


def test_unknown_key_raises(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("truth: /t.h5\ngenerators: []\nbinning_xml: x.xml\nbogus: 1\n")
    with pytest.raises(ValueError, match="bogus"):
        EvalConfig.from_yaml(str(y))


def test_empty_generators_raises(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("truth: /t.h5\ngenerators: []\nbinning_xml: x.xml\n")
    with pytest.raises(ValueError, match="generators"):
        EvalConfig.from_yaml(str(y))


def _minimal(tmp_path, extra=""):
    y = tmp_path / "c.yaml"
    y.write_text(
        "truth: /t.h5\n"
        "generators:\n"
        "  - {label: CaloINN, path: /g.h5}\n"
        "binning_xml: x.xml\n" + extra
    )
    return str(y)


def test_correlation_defaults(tmp_path):
    cfg = EvalConfig.from_yaml(_minimal(tmp_path))
    assert cfg.outlier_frac_max == 0.5
    assert cfg.corr_diff_vmax == 0.5


def test_correlation_overrides(tmp_path):
    cfg = EvalConfig.from_yaml(
        _minimal(tmp_path, "outlier_frac_max: null\ncorr_diff_vmax: 0.25\n"))
    assert cfg.outlier_frac_max is None
    assert cfg.corr_diff_vmax == 0.25


def test_invalid_correlation_options_raise(tmp_path):
    with pytest.raises(ValueError, match="outlier_frac_max"):
        EvalConfig.from_yaml(_minimal(tmp_path, "outlier_frac_max: 0\n"))
    with pytest.raises(ValueError, match="corr_diff_vmax"):
        EvalConfig.from_yaml(_minimal(tmp_path, "corr_diff_vmax: -1\n"))
