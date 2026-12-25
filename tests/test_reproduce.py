"""Runs steps 2 to 7 on the shipped inputs in a temporary copy and compares the
outputs with the committed results/. Takes about 30 seconds."""
import shutil, subprocess, sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["step2_gap_score", "step4_5_sites", "step6_sensitivity",
         "step7_expert_parameters"]
RESULTS = sorted(p.name for p in (ROOT / "results").glob("*.csv"))


@pytest.fixture(scope="session")
def outputs(tmp_path_factory):
    work = tmp_path_factory.mktemp("repo")
    for d in ("code", "data"):
        shutil.copytree(ROOT / d, work / d, ignore=shutil.ignore_patterns("private"))
    for s in STEPS:
        r = subprocess.run([sys.executable, str(work / "code" / f"{s}.py")],
                           capture_output=True, text=True, cwd=work)
        assert r.returncode == 0, f"{s} failed:\n{r.stderr}"
    return work / "generated" / "features"


@pytest.mark.parametrize("name", RESULTS)
def test_matches_committed_result(outputs, name):
    pd.testing.assert_frame_equal(pd.read_csv(outputs / name),
                                  pd.read_csv(ROOT / "results" / name), rtol=1e-6)


def test_grid_is_the_frozen_one():
    cells = pd.read_csv(ROOT / "data" / "grid_1km_cells.csv.gz")
    assert len(cells) == 238_781
    assert cells["cell_id"].is_unique
