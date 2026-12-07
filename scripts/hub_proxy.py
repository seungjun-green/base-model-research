"""Embedded in notebook 03 so an existing sweep can keep using its pinned trainer."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

from base_model_research.config import DEFAULT_TOKENIZER, dump_json
from base_model_research.data import TokenCorpus, file_sha256
from base_model_research.storage import run_lock


def download_proxy_data(api, repo_id, cache_dir, training_targets):
    revision = api.dataset_info(repo_id).sha
    source = {"repo_id": repo_id, "repo_type": "dataset", "revision": revision, "token": api.token}
    manifest = Path(hf_hub_download(filename="manifest.json", cache_dir=cache_dir / "hub", **source))
    # Lazy shard access lets the trainer retain the identity of the complete corpus.
    train = TokenCorpus(manifest.parent, "train", cache_dir=cache_dir)
    validation = TokenCorpus(manifest.parent, "validation", cache_dir=cache_dir)
    if train.manifest.get("tokenizer") != DEFAULT_TOKENIZER or train.total_tokens < training_targets + 1:
        raise ValueError("Expected the prepared TinyLlama corpus with enough tokens for this proxy.")
    required = [entry for start, entry in zip(train.starts, train.entries) if start < training_targets + 1]
    required.extend(validation.entries)
    local = cache_dir / train.fingerprint
    print(f"Using {repo_id} at {revision[:12]} · {sum(e['tokens'] * 4 for e in required) / 1e9:.2f} GB")
    with run_lock(local, blocking=True):
        for entry in tqdm(required, desc="Fetching or verifying proxy shards", unit="shard"):
            path = local / entry["path"]
            if path.is_file() and file_sha256(path) == entry["sha256"]:
                continue
            hf_hub_download(filename=path.name, local_dir=local, force_download=path.exists(), **source)
            if file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Downloaded shard checksum mismatch: {path.name}")
        dump_json(local / "manifest.json", train.manifest)
    return local
