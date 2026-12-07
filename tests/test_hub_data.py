import fnmatch
import json
import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import huggingface_hub
import pytest

from base_model_research.config import DEFAULT_TOKENIZER
from base_model_research.data import TokenCorpus, file_sha256, write_manifest


def test_drive_upload_then_selective_proxy_download(tmp_path, corpus, monkeypatch):
    manifest = write_manifest(
        corpus, TokenCorpus(corpus, "train").manifest["splits"], tokenizer=DEFAULT_TOKENIZER
    )
    (corpus / "tokenizer").mkdir()
    (corpus / "tokenizer/tokenizer_config.json").write_text("{}")
    (corpus / "unrelated.txt").write_text("keep on Drive")
    remote = tmp_path / "hub"
    remote.mkdir()
    api = Mock(token="test-token")
    api.whoami.return_value = {"name": "tester"}
    api.dataset_info.return_value = SimpleNamespace(sha="test-revision", private=True)
    repo_id = "tester/bmr-fineweb-edu-tinyllama"

    def upload_folder(*, repo_id, repo_type, folder_path, allow_patterns):
        assert repo_type == "dataset"
        for p in folder_path.rglob("*"):
            name = p.relative_to(folder_path).as_posix()
            if p.is_file() and any(fnmatch.fnmatchcase(name, pattern) for pattern in allow_patterns):
                (remote / name).parent.mkdir(exist_ok=True)
                shutil.copyfile(p, remote / name)

    def remote_files(*args, **kwargs):
        return [
            SimpleNamespace(path=p.name, size=p.stat().st_size, lfs=SimpleNamespace(sha256=file_sha256(p)))
            for p in remote.glob("*.bin")
        ]

    api.upload_folder.side_effect = upload_folder
    api.list_repo_tree.side_effect = remote_files
    api.upload_file.side_effect = lambda **kw: shutil.copyfile(
        kw["path_or_fileobj"], remote / kw["path_in_repo"]
    )
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: api.token)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token: api)

    notebook = json.loads(Path("notebooks/01_upload_data_to_hf.ipynb").read_text())
    upload = compile(notebook["cells"][-1]["source"], "01_upload_data_to_hf", "exec")
    env = {"SOURCE": corpus, "json": json, "Path": Path}
    first = corpus / manifest["splits"]["train"]["shards"][0]["path"]
    first.rename(corpus / "missing")
    with pytest.raises(FileNotFoundError):
        exec(upload, env)  # noqa: S102 - execute the generated upload cell
    api.create_repo.assert_not_called()
    (corpus / "missing").rename(first)
    exec(upload, env)  # noqa: S102 - execute the generated upload cell
    api.create_repo.assert_called_once_with(repo_id, repo_type="dataset", private=True, exist_ok=True)
    assert (remote / "manifest.json").read_bytes() == (corpus / "manifest.json").read_bytes()
    assert (remote / "tokenizer/tokenizer_config.json").is_file()
    assert not (remote / "unrelated.txt").exists()

    files = []

    def download(*, repo_id, filename, repo_type, revision, token, local_dir=None, cache_dir=None, **kwargs):
        assert (repo_id, repo_type, revision, token) == (
            "tester/bmr-fineweb-edu-tinyllama",
            "dataset",
            "test-revision",
            api.token,
        )
        files.append(filename)
        dest = (local_dir or cache_dir) / filename
        dest.parent.mkdir(exist_ok=True, parents=True)
        return shutil.copyfile(remote / filename, dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    fetch = runpy.run_path("scripts/hub_proxy.py")["download_proxy_data"]
    cache = tmp_path / "runtime"
    local = fetch(api, repo_id, cache, 31)  # 31 targets need the first token of shard two.
    prefix = manifest["splits"]["train"]["shards"][:2]
    expected_shards = [s["path"] for s in prefix + manifest["splits"]["validation"]["shards"]]
    assert files == ["manifest.json", *expected_shards]
    staged = TokenCorpus(local, "train", cache_dir=cache)
    assert staged.fingerprint == manifest["fingerprint"]
    assert staged.read(0, 32).tolist() == TokenCorpus(corpus, "train").read(0, 32).tolist()
    files.clear()
    (local / prefix[0]["path"]).write_bytes(b"corrupt")
    assert fetch(api, repo_id, cache, 31) == local
    assert files == ["manifest.json", prefix[0]["path"]]
