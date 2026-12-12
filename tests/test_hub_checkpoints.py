import hashlib
import json
import runpy
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from base_model_research.config import dump_json
from base_model_research.storage import load_checkpoint, save_validation_checkpoint


def test_checkpoint_backup_recovers_failed_upload_and_restores_run(tmp_path):
    helpers = runpy.run_path("scripts/hub_checkpoints.py")
    output = tmp_path / "experiment/main/standard"
    checkpoints = output / "checkpoints"
    repo = "tester/bmr-main-checkpoints"
    prefix = "standard/test-run/"
    dump_json(output / "run.json", {"fingerprint": "test-run"})
    dump_json(output.parents[1] / "source.json", {"commit": "test-revision"})
    api = Mock()
    files, commits = {}, []

    def info(_repo_id, **kwargs):
        entries = [
            SimpleNamespace(
                rfilename=name, size=len(data), lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
            )
            for name, data in files.items()
        ]
        return SimpleNamespace(private=True, sha=str(len(commits)), siblings=entries)

    def commit(*, repo_id, parent_commit, operations, **kwargs):
        assert repo_id == repo and parent_commit == str(len(commits))
        changes = {}
        for item in operations:
            with item.as_file() as stream:
                changes[item.path_in_repo] = stream.read()
        commits.append(changes)
        files.update(changes)

    api.model_info.side_effect = info
    api.create_commit.side_effect = commit
    backup = helpers["HubCheckpointBackup"](api, repo, output)
    payload = {"step": 603, "model": {"weight": torch.tensor([1.0])}, "optimizer": {"step": 603}}
    first = save_validation_checkpoint(checkpoints, payload)
    (checkpoints / "validation-00001205.pt.tmp").write_bytes(b"partial")
    backup.sync()
    backup.sync()
    assert len(commits) == 1
    assert files[prefix + "checkpoints/" + first.name] == first.read_bytes()
    assert prefix + "source.json" in files
    assert not any(name.endswith(".tmp") for name in files)

    final = save_validation_checkpoint(checkpoints, {**payload, "step": 1205, "optimizer": {"step": 1205}})
    api.create_commit.side_effect = ConnectionError("connection lost")
    with pytest.raises(ConnectionError):
        backup.sync()
    assert json.loads(files[prefix + "checkpoints/latest.json"])["file"] == first.name
    assert final.is_file()
    api.create_commit.side_effect = commit

    # Reopening on the same volume backfills the missing file before entering training.
    with helpers["upload_checkpoints_during_training"](api, repo, output):
        assert [path for path in commits[-1] if path.endswith(".pt")] == [
            prefix + "checkpoints/" + final.name
        ]
        dump_json(output / "result.json", {"status": "complete", "fingerprint": "test-run", "step": 1205})
        (output / "metrics.jsonl").write_text('{"step":1205}\n')
    assert prefix + "result.json" in commits[-1] and prefix + "metrics.jsonl" in commits[-1]
    assert not any(path.endswith(".pt") for path in commits[-1])
    for name, data in files.items():
        restored = tmp_path / "restored" / name.removeprefix(prefix)
        restored.parent.mkdir(parents=True, exist_ok=True)
        restored.write_bytes(data)
    state = load_checkpoint(tmp_path / "restored/checkpoints")
    assert state["optimizer"]["step"] == 1205
    torch.testing.assert_close(state["model"]["weight"], payload["model"]["weight"])


def test_checkpoint_backup_refuses_existing_public_repo(tmp_path):
    api = Mock()
    api.model_info.return_value.private = False
    backup = runpy.run_path("scripts/hub_checkpoints.py")["upload_checkpoints_during_training"]
    with pytest.raises(ValueError, match="private model repository"), backup(api, "tester/public", tmp_path):
        pytest.fail("Should reject the public destination before launching the trainer")
    api.create_commit.assert_not_called()


def test_checkpoint_is_uploaded_while_training_cell_is_still_running(tmp_path):
    repo = "tester/bmr-main-checkpoints"
    output = tmp_path / "experiment/main/modified2"
    api = Mock()
    api.model_info.return_value = SimpleNamespace(private=True, sha="test-head", siblings=[])
    uploaded = Event()

    def commit(**kwargs):
        names = [op.path_in_repo for op in kwargs["operations"]]
        assert "modified2/test-run/checkpoints/validation-00000603.pt" in names
        uploaded.set()

    api.create_commit.side_effect = commit
    backup = runpy.run_path("scripts/hub_checkpoints.py")["upload_checkpoints_during_training"]
    with backup(api, repo, output):
        dump_json(output / "run.json", {"fingerprint": "test-run"})
        save_validation_checkpoint(output / "checkpoints", {"step": 603, "optimizer": {}, "model": {}})
        assert uploaded.wait(timeout=12)
    api.create_commit.assert_called_once()
