"""Main-run backup, embedded in notebooks so it also works with previously pinned trainers."""

import json
from contextlib import contextmanager
from inspect import signature
from pathlib import Path
from threading import Event, Thread

from huggingface_hub import CommitOperationAdd
from huggingface_hub.utils import HfHubHTTPError

from base_model_research.data import file_sha256


class HubCheckpointBackup:
    def __init__(self, api, repo_id, output):
        self.api = api
        self.repo_id = repo_id
        self.output = Path(output)
        self.last_upload = None
        self.checksums = {}

    def sync(self):
        try:
            self._sync()
        except HfHubHTTPError as error:
            # Both notebooks can commit to the same repository from different pods.
            if getattr(error.response, "status_code", None) not in (409, 412):
                raise
            self._sync()

    def _sync(self):
        checkpoints = self.output / "checkpoints"
        pointer_path = checkpoints / "latest.json"
        if not pointer_path.is_file():
            return
        # The trainer atomically replaces the pointer only after the .pt is on disk.
        pointer_bytes = pointer_path.read_bytes()
        pointer = json.loads(pointer_bytes)
        record = (self.output / "run.json").read_bytes()
        fingerprint = json.loads(record)["fingerprint"]
        folder = f"{self.output.name}/{fingerprint}"
        result_path = self.output / "result.json"
        result = result_path.read_bytes() if result_path.is_file() else None
        if result:
            saved = json.loads(result)
            if (saved["status"], saved["fingerprint"], saved["step"]) != (
                "complete",
                fingerprint,
                pointer["step"],
            ):
                result = None
        state = (folder, pointer_bytes, result)
        if state == self.last_upload:
            return

        info = self.api.model_info(self.repo_id, files_metadata=True)
        if not info.private:
            raise ValueError(f"Checkpoint backups require a private model repository: {self.repo_id}")
        remote = {item.rfilename: item for item in info.siblings or ()}
        latest = pointer["file"]
        local = sorted(path for path in checkpoints.glob("validation-*.pt") if path.name <= latest)
        if not local or local[-1].name != latest:
            raise FileNotFoundError(checkpoints / latest)
        prefix = f"{folder}/checkpoints/"
        if any(
            name.startswith(prefix + "validation-") and name.endswith(".pt") and name > prefix + latest
            for name in remote
        ):
            raise ValueError(f"Hugging Face already has a later checkpoint for {folder}.")

        operations = []
        for path in local:
            name = prefix + path.name
            entry = remote.get(name)
            if entry is None:
                operations.append(CommitOperationAdd(name, path))
            stat = path.stat()
            key = (path, stat.st_size, stat.st_mtime_ns)
            if path.name == latest:
                self.checksums[key] = pointer["sha256"]
            if entry is not None:
                if key not in self.checksums:
                    self.checksums[key] = file_sha256(path)
                if entry.size != stat.st_size or entry.lfs is None or entry.lfs.sha256 != self.checksums[key]:
                    raise ValueError(f"Existing Hugging Face checkpoint differs: {name}")

        if operations:
            print(
                f"Uploading {len(operations)} validation checkpoint(s) for {self.output.name} to Hugging Face…",
                flush=True,
            )
        operations.extend(
            [
                CommitOperationAdd(f"{folder}/run.json", record),
                CommitOperationAdd(prefix + "latest.json", pointer_bytes),
            ]
        )
        source = self.output.parents[1] / "source.json"
        if source.is_file():
            operations.append(CommitOperationAdd(f"{folder}/source.json", source.read_bytes()))
        if result:
            operations.extend(
                [
                    CommitOperationAdd(f"{folder}/result.json", result),
                    CommitOperationAdd(f"{folder}/metrics.jsonl", self.output / "metrics.jsonl"),
                ]
            )
        self.api.create_commit(
            repo_id=self.repo_id,
            repo_type="model",
            operations=operations,
            parent_commit=info.sha,
            commit_message=f"Back up {self.output.name} through update {pointer['step']}",
        )
        self.last_upload = state
        print(
            f"Hugging Face backup through update {pointer['step']}: https://huggingface.co/{self.repo_id}/tree/main/{folder}",
            flush=True,
        )


@contextmanager
def upload_checkpoints_during_training(api, repo_id, output):
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise ValueError(f"Checkpoint backups require a private model repository: {repo_id}")
    # Older hub clients first check write access when they create a commit.
    check_access = getattr(api, "auth_check", None)
    if check_access is not None and "write" in signature(check_access).parameters:
        check_access(repo_id, repo_type="model", write=True)
    backup = HubCheckpointBackup(api, repo_id, output)
    backup.sync()  # Catch up immediately when reopening a run with existing checkpoints.
    stop = Event()

    def watch():
        delay = 3
        while not stop.wait(delay):
            try:
                backup.sync()
                delay = 3
            except Exception as error:  # noqa: BLE001 - a Hub outage must not terminate local training.
                print(
                    f"Hugging Face backup failed. Local training continues. Retrying in 30s: {error}",
                    flush=True,
                )
                delay = 30

    worker = Thread(target=watch, name="checkpoint-upload", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        try:
            backup.sync()  # Wait for the final checkpoint and result before the cell finishes.
        except Exception as error:
            raise RuntimeError(
                f"Hugging Face backup is incomplete. Local files are in {output}. "
                "Rerun the cell with a writable HF_TOKEN to retry."
            ) from error
