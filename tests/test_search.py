import json
import sys
from pathlib import Path

import pytest

from base_model_research.config import ModelConfig, canonical_json
from base_model_research.search import generate_trials, load_trials, summarize


def test_shared_trials_reproducible_and_in_range(tmp_path):
    first = generate_trials("configs/search.yaml", tmp_path / "a.json")
    second = generate_trials("configs/search.yaml", tmp_path / "b.json")
    assert canonical_json(first) == canonical_json(second)
    assert len(first["trials"]) == 32
    for trial in first["trials"]:
        for name, value in trial["hyperparameters"].items():
            low, high = first["settings"]["ranges"][name]
            assert low <= value <= high
    assert generate_trials("configs/search.yaml", tmp_path / "a.json") == first


def test_manifest_tampering_rejected(tmp_path):
    path = tmp_path / "trials.json"
    manifest = generate_trials("configs/search.yaml", path)
    manifest["trials"][0]["hyperparameters"]["learning_rate"] *= 2
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fingerprint"):
        load_trials(path)


def test_followup_notebooks_launch_their_own_eight_new_trials(tmp_path):
    from unittest.mock import Mock

    repo = Path.cwd()
    old = load_trials(repo / "experiments/trials_seed42.json")
    parents = {trial["id"]: trial["hyperparameters"] for trial in old["trials"]}
    used = {canonical_json(hp) for hp in parents.values()}
    for number, name, config, prefix in [
        ("02", "standard", "standard", "S"),
        ("03", "modified2", "attention_ffn_alpha", "M"),
    ]:
        path = repo / "notebooks" / f"{number}_{name}_proxy_followup.ipynb"
        cells = [c["source"] for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
        family = ModelConfig.load(repo / "configs" / "models" / f"{config}_proxy.yaml").family
        launch = Mock()
        env = {
            "REPO": tmp_path / "checkout_without_followup_manifests",
            "RUNS": tmp_path / name,
            "DATA": tmp_path,
            "PROXY_DATA": tmp_path,
            "model_family": family,
            "json": json,
            "sys": sys,
            "proxy_sweep_args": lambda *args: ["--model", args[2]],
            "run_with_progress": launch,
        }
        exec(cells[1], env)  # noqa: S102 - exercise the checked-in notebook's controls.
        assert env["RUN_FULL"] and not env["RUN_SMOKE"] and env["MICROBATCH_SIZE"] == 16
        for cell in cells[4:]:
            exec(cell, env)  # noqa: S102 - exercise the notebook's launcher and both run cells.
        launch.assert_called_once()
        (command,) = launch.call_args.args
        assert "--end" not in command and command[command.index("--model") + 1] == config
        manifest_path = Path(command[command.index("--trials") + 1])
        assert manifest_path.parent == env["RUNS"]
        manifest = load_trials(manifest_path)
        assert manifest == load_trials(repo / "experiments" / f"{name}_followup.json")
        assert manifest["source_manifest_fingerprint"] == old["fingerprint"]
        assert manifest["family"] == family
        assert [trial["id"] for trial in manifest["trials"]] == [f"{prefix}{i}" for i in range(1, 9)]
        for trial in manifest["trials"]:
            hp = trial["hyperparameters"]
            parent = parents[trial["parent_trial"]]
            assert hp.keys() == parent.keys()
            assert [key for key in hp if hp[key] != parent[key]] == [trial["changed_parameter"]]
            assert canonical_json(hp) not in used
            used.add(canonical_json(hp))


def test_pending_trials_do_not_produce_final_winner(tmp_path):
    manifest = generate_trials("configs/search.yaml", tmp_path / "trials.json")
    summarize(tmp_path / "standard", manifest, "standard")
    assert (tmp_path / "standard" / "results.csv").exists()
    assert not (tmp_path / "standard" / "best_hparams.json").exists()


@pytest.mark.parametrize("damage", ["missing_metadata", "wrong_fingerprint", "short_budget"])
def test_selection_rejects_unrelated_or_incomplete_results(tmp_path, damage):
    trials = [{"id": f"trial_{i:03d}", "hyperparameters": {"learning_rate": 0.001}} for i in range(2)]
    for trial in trials:
        directory = tmp_path / trial["id"]
        directory.mkdir()
        metadata = {
            "model": {"family": "standard"},
            "training": {},
            "data_fingerprint": "data",
            "fingerprint": trial["id"],
            "hyperparameters": trial["hyperparameters"],
            "token_budget": 100,
            "environment": {},
        }
        result = {
            "status": "complete",
            "fingerprint": trial["id"],
            "consumed_tokens": 100,
            "validation_loss": 1.0,
        }
        if trial is trials[-1]:
            if damage == "wrong_fingerprint":
                result["fingerprint"] = trials[0]["id"]
            elif damage == "short_budget":
                result["consumed_tokens"] -= 1
        if trial is trials[0] or damage != "missing_metadata":
            (directory / "run.json").write_text(json.dumps(metadata))
        (directory / "result.json").write_text(json.dumps(result))

    with pytest.raises(ValueError, match="trial_001"):
        summarize(tmp_path, {"trials": trials, "fingerprint": "manifest"}, "standard")
    assert not (tmp_path / "best_hparams.json").exists()
