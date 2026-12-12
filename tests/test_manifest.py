"""run_manifest.json and the dataset revision pins (CPU, no network)."""
import json
import re

from vivace.envs.revisions import DATASET_REVISIONS
from vivace.scripts.train import build_trainer_config, load_config
from vivace.utils.manifest import write_run_manifest

COLO = "vivace/configs/gsm8k/dapo_0.5b_colo.yaml"


def test_manifest_records_config_versions_and_pins(tmp_path):
    cfg = build_trainer_config(load_config(COLO))
    path = write_run_manifest(cfg, str(tmp_path / "run"), argv=["vivace-train", "--config", COLO])
    m = json.loads(open(path).read())
    assert m["config"]["model_name"] == cfg.model_name
    assert m["config"]["rl"]["loss_type"] == cfg.rl.loss_type      # nested RLConfig is serialised
    assert m["argv"] == ["vivace-train", "--config", COLO]
    assert m["seed"]["base"] == cfg.seed
    assert m["packages"]["torch"] and m["packages"]["transformers"]
    assert m["dataset_revisions"] == DATASET_REVISIONS
    assert set(m["git"]) == {"commit", "dirty"}


def test_every_loader_passes_a_pinned_revision():
    import pathlib
    src = "".join(p.read_text() for p in pathlib.Path("vivace/envs").glob("*.py"))
    calls = re.findall(r'load_dataset\(\s*"([^"]+)"(.*?)\)\n', src, flags=re.S)
    assert calls, "no load_dataset calls found"
    for repo, rest in calls:
        assert repo in DATASET_REVISIONS, f"{repo} has no pinned revision"
        assert f'revision=DATASET_REVISIONS["{repo}"]' in rest, f"{repo} is loaded without its pin"
    assert all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in DATASET_REVISIONS.values())
