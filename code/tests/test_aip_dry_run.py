import importlib.util
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[2] / "paper"


def _load_check_aip():
    spec = importlib.util.spec_from_file_location("check_aip", PAPER / "check_aip.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_aip_single_file_dry_run(tmp_path):
    if not (PAPER / "main.bbl").exists():
        pytest.skip("main.bbl is a build artifact (not tracked); run ./run.sh first")
    check_aip = _load_check_aip()
    single, n_bibitems = check_aip.build_single_tex()
    assert n_bibitems == 50
    assert check_aip.check_static(single, n_bibitems) == []
    assert "\\input{" not in single
    rc = check_aip.main(["--out", str(tmp_path / "main_single.tex")])
    assert rc == 0
    assert (tmp_path / "main_single.tex").exists()
    assert (tmp_path / "sn-jnl.cls").exists()
