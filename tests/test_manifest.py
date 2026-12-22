"""run_manifest.json (CPU, no network)."""
import json

from vivace.config import load_config
from vivace.envs.math import SETS
from vivace.utils.manifest import write_run_manifest

COLO = "experiments/gsm8k_0.5b.yaml"


def test_manifest_records_config_versions_and_pins(tmp_path):
    cfg = load_config(COLO)
    path = write_run_manifest(cfg, str(tmp_path / "run"), argv=["vivace-train", "--config", COLO])
    m = json.loads(open(path).read())
    assert m["config"]["model_name"] == cfg.model_name
    assert m["config"]["rl"]["loss_type"] == cfg.rl.loss_type      # nested RLConfig is serialised
    assert m["argv"] == ["vivace-train", "--config", COLO]
    assert m["seed"]["base"] == cfg.seed
    assert m["packages"]["torch"] and m["packages"]["transformers"]
    assert m["dataset_revisions"]["openai/gsm8k"] == SETS["gsm8k"].revision
    assert len(m["dataset_revisions"]) == len(SETS)
    assert set(m["git"]) == {"commit", "dirty"}
