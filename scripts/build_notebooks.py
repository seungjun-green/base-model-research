"""Generate the experiment notebooks from the shared Python implementation."""

import json
import textwrap
from pathlib import Path
from pprint import pformat

ROOT = Path(__file__).resolve().parents[1]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip() + "\n"}


def code(text):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": textwrap.dedent(text).strip() + "\n",
    }


def storage_cell(experiment, data_folder):
    return code(f"""
        # Experiment storage
        USE_GOOGLE_DRIVE = True

        from pathlib import Path
        import os

        default_workspace = "/content/bmr" if Path("/content").is_dir() else "~/bmr-workspace"
        WORKSPACE = Path(os.environ.get("BMR_WORKSPACE", default_workspace)).expanduser().resolve()
        EXPERIMENT = "{experiment}"
        DATA = WORKSPACE / "data" / "{data_folder}"
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            my_drive = Path("/content/drive/MyDrive")
            if not my_drive.is_dir():
                raise RuntimeError("Mount Google Drive before continuing.")
            storage = my_drive / "bmr"
        else:
            storage = WORKSPACE
        RUNS = storage / "runs" / EXPERIMENT
        SAVED_DATA = storage / "data" / "{data_folder}"
        print("Experiment outputs:", RUNS)
    """)


HF_ACCOUNT = textwrap.dedent("""
    from getpass import getpass
    from huggingface_hub import HfApi, get_token

    api = HfApi(token=get_token() or getpass("Hugging Face token (hidden): "))
    repo_id = api.whoami()["name"] + "/bmr-fineweb-edu-tinyllama"
""").strip()


def hub_proxy_storage(experiment, data_folder="hf_proxy_shards"):
    return code(f"""
        # Experiment storage
        import os
        from pathlib import Path

        in_colab = Path("/content").is_dir() and not Path("/workspace").is_dir()
        USE_GOOGLE_DRIVE = in_colab  # Save Colab results to Drive. RunPod uses its volume disk.
        default_workspace = "/workspace/bmr" if Path("/workspace").is_dir() else "~/bmr-workspace"
        if in_colab:
            default_workspace = "/content/bmr"
        WORKSPACE = Path(os.environ.get("BMR_WORKSPACE", default_workspace)).expanduser().resolve()
        EXPERIMENT = "{experiment}"
        DATA = WORKSPACE / "data" / "{data_folder}"
        if USE_GOOGLE_DRIVE:
            from google.colab import drive
            drive.mount("/content/drive")
            storage = Path("/content/drive/MyDrive/bmr")
        else:
            storage = WORKSPACE
        RUNS = storage / "runs" / EXPERIMENT
        print("Experiment outputs:", RUNS)
    """)


BOOTSTRAP = """
    def run(*arguments):
        subprocess.run([sys.executable, "-m", "base_model_research.cli", *map(str, arguments)],
                       cwd=REPO, check=True)
"""


def write_notebook(name, cells, metadata):
    content = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            **metadata,
        },
        "cells": cells,
    }
    for index, cell in enumerate(content["cells"]):
        cell["id"] = f"cell-{index:03d}"
    path = ROOT / "notebooks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")


def notebook(
    name,
    title,
    cells,
    *,
    proxy_controls=None,
    hub_proxy=False,
    benchmark=False,
    gpu=True,
    experiment="standard_vs_gated_160m_tinyllama",
    data_folder="fineweb_edu_tinyllama",
):
    setup = (ROOT / "scripts" / "colab_setup.py").read_text()
    bootstrap = (
        "# Set up experiment runtime\n"
        + setup
        + f"\nREPO = setup_colab(WORKSPACE, RUNS, benchmark={benchmark})\n"
    )
    if proxy_controls is not None:
        bootstrap += textwrap.dedent("""
            sys.path.insert(0, str(REPO / "src"))
            from base_model_research.progress import run_with_progress

        """)
        bootstrap += (ROOT / "scripts" / "colab_proxy.py").read_text()
        if hub_proxy:
            bootstrap += "\n" + (ROOT / "scripts" / "hub_proxy.py").read_text()
    else:
        bootstrap += textwrap.dedent(BOOTSTRAP)
    runtime = "Select the RTX PRO 6000 GPU" if gpu else "Select a CPU runtime"
    instructions = (
        "Run on an RTX PRO 6000 in RunPod JupyterLab or Colab. Run the CPU upload notebook once first. "
        "Use a Hugging Face read token for the same account. Set HF_TOKEN or enter it at the hidden prompt."
        if hub_proxy
        else f"{runtime} in Colab, run the cells in order, and approve the Google Drive mount when prompted."
    )
    write_notebook(
        name,
        [
            markdown(f"# {title}\n\n{instructions}"),
            hub_proxy_storage(experiment) if hub_proxy else storage_cell(experiment, data_folder),
            *([proxy_controls] if proxy_controls is not None else []),
            code(bootstrap),
            *cells,
        ],
        {**({"accelerator": "GPU"} if gpu else {}), "colab": {"name": name}},
    )


notebook(
    "00_setup_and_checks.ipynb",
    "Setup, correctness checks, and GPU profiling",
    [
        code("""
        subprocess.run(["nvidia-smi"], check=True)
        run("environment", "--output", RUNS / "environment.json")
        run("check", "--device", "cpu", "--output", RUNS / "checks.json")
    """),
        markdown(
            "Run these GPU diagnostics before full sweeps. Inspect activation magnitudes across widths "
            "for collapse or growth; the new gated architecture has no guaranteed transfer result."
        ),
        code("""
        for family in ("standard", "modified"):
            run("coordinate-check", "--model", f"configs/models/{family}_proxy.yaml",
                "--output", RUNS / f"{family}_coordinates.json")
    """),
        markdown(
            "This cell profiles all four models using synthetic data. If a model runs out of GPU memory, "
            "reduce the microbatch size and rerun the cell. Training uses each model's saved settings."
        ),
        code("""
        MICROBATCH_SIZE = 4  # Must divide the global batch size of 128.
        for model in ("standard_proxy", "modified_proxy", "standard_main", "modified_main"):
            print(f"Profiling {model}…", flush=True)
            run("profile", "--model", f"configs/models/{model}.yaml",
                "--microbatch-size", MICROBATCH_SIZE, "--output", RUNS / f"{model}_profile.json")
    """),
    ],
)

notebook(
    "01_prepare_data.ipynb",
    "Prepare the shared FineWeb-Edu token corpus",
    [
        markdown(
            "Prepare once and reuse for every run. Default: 2,048 held-out whole documents, followed by "
            "3,167,907,840 training targets plus one lookahead token. uint32 tokens occupy about 12.7 GB "
            "in decimal units, plus validation, tokenizer and caches. If preparation stops, rerun this cell. "
            "Tokenization starts over if needed. A partial Drive copy resumes from verified shards."
        ),
        code("""
        import shutil
        from base_model_research.config import DEFAULT_TOKENIZER, DEFAULT_TRAINING_TARGETS

        print("Free disk GB:", shutil.disk_usage(WORKSPACE).free / 1e9)
        prepared = SAVED_DATA if (SAVED_DATA / "manifest.json").is_file() else DATA
        if not (prepared / "manifest.json").is_file():
            run("prepare-data", "--output", prepared)
        manifest = json.loads((prepared / "manifest.json").read_text())
        if (manifest["tokenizer"] != DEFAULT_TOKENIZER
                or manifest["splits"]["train"]["tokens"] < DEFAULT_TRAINING_TARGETS + 1):
            raise ValueError(f"Expected the full TinyLlama-tokenized experiment corpus at {prepared}.")
        if prepared != SAVED_DATA:
            run("copy-data", "--source", prepared, "--destination", SAVED_DATA)
        print("Prepared corpus:", SAVED_DATA)
    """),
    ],
    gpu=False,
)

write_notebook(
    "local/01_prepare_data.ipynb",
    [
        markdown("""
            # Prepare FineWeb-Edu on your Mac

            Open this notebook in the project with your local Python 3 kernel and choose **Run All**.
            Your CPU streams FineWeb-Edu, tokenizes with the TinyLlama 32k tokenizer, and saves the corpus in
            **Downloads → fineweb_edu_tinyllama**. Allow about 12.7 GB for tokens plus room for caches.
            After the validation documents, the progress bar shows training tokens per second and time remaining.
            Keep the Mac awake while this runs. Interrupting tokenization discards the partial run.
        """),
        code("""
            from pathlib import Path
            import shutil
            import sys

            # Change this path if you want to use an external disk.
            OUTPUT = Path.home() / "Downloads" / "fineweb_edu_tinyllama"
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            print(f"Output folder: {OUTPUT}")
            print(f"Free disk space: {shutil.disk_usage(OUTPUT.parent).free / 1e9:.1f} GB")

            cwd = Path.cwd()
            repo = next((p for p in (cwd, *cwd.parents) if (p / "src/base_model_research/data.py").is_file()), None)
            if repo is None:
                raise RuntimeError("Open this notebook inside the base-model-research project folder.")
            sys.path.insert(0, str(repo / "src"))
            from base_model_research.config import DEFAULT_TOKENIZER, DEFAULT_TRAINING_TARGETS
            from base_model_research.data import TokenCorpus, prepare_data
            from tqdm.auto import tqdm
        """),
        code("""
            if not (OUTPUT / "manifest.json").is_file():
                print("Opening FineWeb-Edu. The first 2,048 documents go to validation.", flush=True)
                with tqdm(
                    total=DEFAULT_TRAINING_TARGETS + 1, desc="Training tokens", unit="tok", unit_scale=True, mininterval=1
                ) as progress:
                    prepare_data(OUTPUT, on_progress=progress.update)

            train = TokenCorpus(OUTPUT, "train")
            validation = TokenCorpus(OUTPUT, "validation")
            manifest = train.manifest
            if (
                train.total_tokens < DEFAULT_TRAINING_TARGETS + 1
                or manifest.get("dataset") != "HuggingFaceFW/fineweb-edu"
                or manifest.get("dataset_config") != "sample-100BT"
                or manifest.get("tokenizer") != DEFAULT_TOKENIZER
                or manifest.get("validation_documents") != 2048
                or not (OUTPUT / "tokenizer" / "tokenizer_config.json").is_file()
            ):
                raise ValueError(f"The folder at {OUTPUT} does not contain the full experiment corpus.")
            print(f"Training targets: {train.total_tokens - 1:,}   Validation tokens: {validation.total_tokens:,}")
            print(f"Ready to upload: {OUTPUT}")
        """),
        markdown("""
            When the cell prints **Ready to upload**, drag the entire **fineweb_edu_tinyllama** folder from Finder
            into **My Drive → bmr → data** in your browser. After the upload finishes, the manifest should
            be at `My Drive/bmr/data/fineweb_edu_tinyllama/manifest.json`. Continue with **02_standard_proxy_search**
            in Colab.
        """),
    ],
    {},
)

write_notebook(
    "01_upload_data_to_hf.ipynb",
    [
        markdown("""
            # Upload the prepared FineWeb-Edu corpus to Hugging Face

            Select a **CPU** runtime and **Run all**. Mount the Drive containing
            `My Drive/bmr/data/fineweb_edu_tinyllama`. Use a Hugging Face token with write access
            to your personal datasets. You can use a Colab secret named `HF_TOKEN` or the hidden prompt.
            This uploads the original shards, tokenizer, and manifest to your own private dataset.
        """),
        code("""
            from pathlib import Path
            import json
            import subprocess
            import sys
            from google.colab import drive

            drive.mount("/content/drive")
            SOURCE = Path("/content/drive/MyDrive/bmr/data/fineweb_edu_tinyllama")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface-hub>=0.30,<2"], check=True)
        """),
        code(
            HF_ACCOUNT
            + "\n\n"
            + textwrap.dedent("""
            manifest_file = SOURCE / "manifest.json"
            manifest = json.loads(manifest_file.read_text())
            if (manifest["tokenizer"] != "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
                    or manifest["dtype"] != "<u4" or manifest["format_version"] != 1):
                raise ValueError(f"Expected the prepared TinyLlama-tokenized corpus at {SOURCE}.")
            shards = [s for split in ("train", "validation") for s in manifest["splits"][split]["shards"]]
            for shard in shards:
                name = shard["path"]
                if Path(name).name != name or (SOURCE / name).stat().st_size != 4 * shard["tokens"]:
                    raise ValueError(f"Invalid shard in Drive: {name}")
            if not (SOURCE / "tokenizer/tokenizer_config.json").is_file():
                raise FileNotFoundError("Missing tokenizer/tokenizer_config.json in Drive.")

            api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
            if not api.dataset_info(repo_id).private:
                raise ValueError(f"{repo_id} is public. Set its visibility to private before uploading.")
            print(f"Uploading {len(shards)} shards and the tokenizer to {repo_id}…", flush=True)
            api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=SOURCE,
                              allow_patterns=[s["path"] for s in shards] + ["tokenizer/*"])
            uploaded = {item.path: item for item in api.list_repo_tree(repo_id, repo_type="dataset")}
            for shard in shards:
                item = uploaded[shard["path"]]
                if item.size != shard["tokens"] * 4 or (item.lfs and item.lfs.sha256 != shard["sha256"]):
                    raise ValueError(f"Uploaded shard differs from the manifest: {item.path}")
            # Publish the manifest after all shards have arrived.
            api.upload_file(repo_id=repo_id, repo_type="dataset", path_or_fileobj=manifest_file,
                            path_in_repo="manifest.json")
            print(f"Ready for notebook 03: https://huggingface.co/datasets/{repo_id}")
        """)
        ),
    ],
    {"colab": {"name": "01_upload_data_to_hf.ipynb"}},
)


def proxy_search_notebook(family, number, model_family, experiment, architecture, *, followup=None):
    hub_proxy = family != "standard" or followup is not None
    filename = f"{number}_{family}_proxy_search.ipynb"
    trial_set = "32 shared trials"
    count = 32
    first_id = "trial_000"
    first_label = "trial 000"
    trial_args = ""
    full_by_default = family == "modified" or followup is not None
    introduction = []
    trial_cells = []
    data_header = "# Copy proxy data from Google Drive to /content"
    data_call = 'stage_proxy_data(SAVED_DATA, DATA, proxy_training_targets(REPO, "standard"))'
    cache_option = ""
    if hub_proxy:
        data_header = "# Download proxy shards from Hugging Face\n" + HF_ACCOUNT + "\n"
        data_call = f'download_proxy_data(api, repo_id, DATA, proxy_training_targets(REPO, "{family}"))'
        cache_option = '"--cache-dir", str(DATA), '
    if followup:
        manifest_path = f"experiments/{followup}_followup.json"
        manifest = json.loads((ROOT / manifest_path).read_text())
        if manifest["family"] != model_family:
            raise ValueError(f"{manifest_path} belongs to a different model family")
        trials = manifest["trials"]
        count = len(trials)
        first_id = first_label = trials[0]["id"]
        trial_set = f"{count} follow-up trials"
        filename = f"{number}_{followup}_proxy_followup.ipynb"
        trial_args = '"--trials", str(TRIALS_FILE), '
        trial_cells.append(
            code(
                "# This notebook carries its own eight settings for upload to RunPod or Colab.\n"
                "from base_model_research.config import dump_json\n"
                "from base_model_research.storage import run_lock\n\n"
                f"TRIALS_FILE = RUNS / '{followup}_followup.json'\n"
                f"trial_manifest = {pformat(manifest, width=100, sort_dicts=False)}\n"
                "with run_lock(RUNS, blocking=True):\n"
                "    dump_json(TRIALS_FILE, trial_manifest)"
            )
        )
        table = ["| Trial | Based on | Changed setting | New value |", "|---|---|---|---:|"]
        for trial in trials:
            key = trial["changed_parameter"]
            value = trial["hyperparameters"][key]
            table.append(f"| {trial['id']} | {trial['parent_trial']} | `{key}` | {value} |")
        if followup == "standard":
            rationale = (
                "Standard’s best trial was `trial_004` (validation loss 4.4548), ahead of "
                "`trial_006` (4.6281) and `trial_008` (4.6696). Six trials refine the winner. "
                "The other two try a new learning rate for each runner-up."
            )
        else:
            rationale = (
                "Modified2’s three best trials were within 0.008 validation loss of each other. "
                "Three candidates refine `trial_031` (4.5635), three refine `trial_006` (4.5691), "
                "and two refine `trial_023` (4.5710)."
            )
        introduction.append(
            markdown(
                rationale
                + "\n\nEach new trial inherits four exact settings from the named trial in this architecture’s "
                "original sweep and changes the fifth. All trials train from scratch on 20 tokens per parameter "
                "with seed 42 and 20 validations.\n\n"
                + "\n".join(table)
                + "\n\nRun All trains the eight trials. Rerunning skips finished trials in this experiment. "
                "The winner is the lowest final validation loss among these eight. "
                "See `results.csv` and `best_hparams.json` in the printed sweep folder."
            )
        )
    elif family == "attention_ffn_alpha":
        introduction.append(
            markdown("""
            Layers 2–28 each learn **two independent scalars**, both initialized to zero.

            ```python
            current_attention = Attention(RMSNorm(x))
            h = x + current_attention + alpha_attn * previous_attention
            current_ffn = SwiGLU_FFN(RMSNorm(h))
            output = h + current_ffn + alpha_ffn * previous_ffn
            ```

            Layer 1 uses ordinary residual additions. Each subsequent layer receives the preceding
            layer's projected attention output and down-projected FFN output. The two residual sums use no ReLU.
            The proxy has 13,326,390 parameters. Each trial trains on 266,527,800 TinyLlama targets (20 per parameter).

            **Run all** initially trains trial 000. Set `RUN_FULL = True` for the same 32 settings as the
            standard and attention-only sweeps. A completed trial 000 is reused within this sweep.
            At each of 20 validations, `metrics.jsonl` records the loss, `alpha_by_layer` (attention),
            and `ffn_alpha_by_layer` (FFN). The full sweep also writes `results.csv` and `best_hparams.json`.
        """)
        )
    elif family == "modified":
        introduction.append(
            markdown("""
            Each layer computes `h = x + current_attention + alpha * previous_attention`.
            Layer 1 uses `h = x + current_attention`. Layers 2–28 learn one scalar each,
            starting at zero. The FFN still receives `RMSNorm(h)` and uses SwiGLU.
            The 32 trials use the standard sweep's hyperparameter list and full-width backbone. Each trial trains on
            266,527,260 TinyLlama tokens and saves all 27 alphas at each of 20 validations.
            This sweep starts at trial 000 and skips trials already finished in this experiment.
        """)
        )
    notebook(
        filename,
        f"{architecture}: {trial_set}",
        [
            *introduction,
            code(
                data_header
                + "\n"
                + textwrap.dedent(f"""
            model_family = ModelConfig.load(REPO / "configs/models/{family}_proxy.yaml").family
            if model_family != "{model_family}":
                raise ValueError("This experiment is pinned to a different architecture. "
                                 "Set EXPERIMENT to '{experiment}' and rerun setup.")
            PROXY_DATA = {data_call}
            print(f"Proxy data ready at {{PROXY_DATA}}.")
        """).lstrip()
            ),
            *trial_cells,
            code(f"""
            FAMILY_RUNS = RUNS / "proxy" / model_family
            print("Sweep results:", FAMILY_RUNS)

            def run_proxy(*, first_only=False):
                sweep_args = proxy_sweep_args(REPO, RUNS, "{family}", MICROBATCH_SIZE, PROXY_DATA)
                options = ["--end", 1] if first_only else []
                print("Starting the {family} proxy trainer…", flush=True)
                run_with_progress([sys.executable, "-u", "-m", "base_model_research.cli", "sweep",
                                   *sweep_args, {cache_option}{trial_args}*map(str, options)], cwd=REPO)
        """),
            code(f"""
            # Smoke run · train {first_label} on 20 tokens per parameter
            if RUN_SMOKE:
                run_proxy(first_only=True)
                result = json.loads((FAMILY_RUNS / "{first_id}" / "result.json").read_text())
                print(f"{first_label.capitalize()} is {{result['status']}} at step {{result['step']}}.")
            else:
                print("Smoke run disabled.")
        """),
            code(f"""
            # Full run · all {count} trials
            if RUN_FULL:
                run_proxy()
                winner = FAMILY_RUNS / "best_hparams.json"
                if winner.exists():
                    best = json.loads(winner.read_text())
                    print(f"Winner: {{best['trial_id']}} · validation loss {{best['validation_loss']:.4f}}")
                    print(best["hyperparameters"])
                else:
                    print("No winner yet. See", FAMILY_RUNS / "results.csv")
            else:
                print("Full run disabled.")
        """),
        ],
        experiment=experiment,
        hub_proxy=hub_proxy,
        proxy_controls=code(f"""
            # Run controls
            MICROBATCH_SIZE = {16 if hub_proxy else 4}  # Sequences per GPU microbatch. Choose a divisor of 128.
            RUN_SMOKE = {not full_by_default}
            RUN_FULL = {full_by_default}
            # RUN_SMOKE trains one full trial (~267M tokens, 20 validations).
            # RUN_FULL runs the {count}-trial search and skips completed trials, including {first_label}.
        """),
    )


for sweep_spec in (
    ("standard", "02", "standard", "standard_vs_gated_160m_tinyllama", "Standard 13.3M proxy"),
    (
        "modified",
        "03",
        "previous_attention_with_alpha",
        "learned_alpha_no_relu_proxy_sweep",
        "Modified 13.3M proxy · learned previous attention without ReLU",
    ),
    (
        "attention_ffn_alpha",
        "03",
        "previous_attention_and_ffn_with_alpha",
        "attention_ffn_alpha_proxy_sweep",
        "13.3M proxy · learned previous attention and FFN outputs without ReLU",
    ),
):
    proxy_search_notebook(*sweep_spec)

proxy_search_notebook(
    "standard", "02", "standard", "standard_proxy_followup_8", "Standard 13.3M proxy", followup="standard"
)
proxy_search_notebook(
    "attention_ffn_alpha",
    "03",
    "previous_attention_and_ffn_with_alpha",
    "modified2_proxy_followup_8",
    "Modified2 · independent attention and FFN weights without ReLU",
    followup="modified2",
)

followup_manifests = {
    name: json.loads((ROOT / f"experiments/{name}_followup.json").read_text())
    for name in ("standard", "modified2")
}
notebook(
    "standard_and_modified2_proxy_followup.ipynb",
    "Standard and modified2 proxy follow-ups on one GPU",
    [
        markdown("""
            **Run All** trains S1–S8 on the standard proxy, then M1–M8 on modified2, which learns
            separate weights for the previous attention and FFN outputs. Each architecture uses the
            eight settings from its own follow-up notebook and trains on 20 tokens per parameter per trial.

            Both sweeps share the downloaded shards. Each saves `results.csv` and `best_hparams.json`
            in its original results folder. Rerunning on the same volume skips finished trials.
            An interrupted proxy trial restarts from its seed.
        """),
        code(
            textwrap.dedent("""
                # Reuse the same runs and trainer revisions as the individual notebooks.
                modified2_runs = RUNS.with_name("modified2_proxy_followup_8")
                modified2_repo = setup_colab(WORKSPACE, modified2_runs, benchmark=False)
                sweeps = {
                    "standard": (REPO, RUNS, "standard"),
                    "modified2": (modified2_repo, modified2_runs, "attention_ffn_alpha"),
                }
            """).strip()
            + f"\n\nmanifests = {pformat(followup_manifests, width=110, sort_dicts=False)}"
        ),
        code(
            "# Download the shared proxy shards once\n"
            + HF_ACCOUNT
            + "\n\n"
            + textwrap.dedent("""
                targets = []
                for name, (repo, runs, config) in sweeps.items():
                    model = ModelConfig.load(repo / "configs/models" / f"{config}_proxy.yaml")
                    if model.family != manifests[name]["family"]:
                        raise ValueError(f"The {name} trial list and model configuration use different architectures.")
                    targets.append(proxy_training_targets(repo, config))
                PROXY_DATA = download_proxy_data(api, repo_id, DATA, max(targets))
            """).strip()
        ),
        code("""
            def train_followup(name, *, first_only=False):
                repo, runs, config = sweeps[name]
                manifest = manifests[name]
                trials_file = runs / f"{name}_followup.json"
                with run_lock(runs, blocking=True):
                    dump_json(trials_file, manifest)
                results = runs / "proxy" / manifest["family"]
                print(f"{name} results: {results}", flush=True)
                args = proxy_sweep_args(repo, runs, config, MICROBATCH_SIZE, PROXY_DATA)
                command = [
                    sys.executable, "-u", "-m", "base_model_research.cli", "sweep", *args,
                    "--training", str(repo / "configs/training.yaml"),
                    "--cache-dir", str(DATA), "--trials", str(trials_file),
                ]
                if first_only:
                    command.extend(["--end", "1"])
                # Import the trainer from this sweep's checkout even if the other sweep pinned a different commit.
                run_with_progress(command, cwd=repo / "src")
                winner = results / "best_hparams.json"
                if winner.is_file():
                    best = json.loads(winner.read_text())
                    print(f"{name} winner: {best['trial_id']} · final validation loss {best['validation_loss']:.4f}")
        """),
        code("""
            # Optional smoke run · first full-budget trial of each architecture
            if RUN_SMOKE:
                train_followup("standard", first_only=True)
                train_followup("modified2", first_only=True)
        """),
        code("""
            # Full run · eight standard trials, followed by eight modified2 trials
            if RUN_FULL:
                train_followup("standard")
                train_followup("modified2")
        """),
    ],
    experiment="standard_proxy_followup_8",
    hub_proxy=True,
    proxy_controls=code("""
        # Run controls
        MICROBATCH_SIZE = 16
        RUN_SMOKE = False  # Train S1 and M1 in the smoke cell.
        RUN_FULL = True    # Train all 16 trials, skipping finished trials.
    """),
)

notebook(
    "compare_gate_variants.ipynb",
    "Compare three gated proxies on trial 000",
    [
        markdown("""
            Each proxy uses **trial 000**, the settings under which the original gated proxy diverged.
            All three use seed 42, the same ordered TinyLlama-tokenized FineWeb-Edu data, and the same
            held-out validation set. They run sequentially for 20 training tokens per parameter with
            20 validations per full run. The parameter counts and total updates can differ.

            In the table, `x` is the input to the sublayer, `y` its output, and `p` the previous
            layer's output from the **same kind of sublayer**. Multiplication `⊙` is elementwise.

            | Variant | Output passed to the next sublayer |
            |---|---|
            | 1 · add_previous | GELU(W₁x) ⊙ (W₂y) + p |
            | 2 · scale_previous | GELU(W₁x) ⊙ (W₂y) + αp |
            | 3 · multiply_previous | GELU(ReLU(x + y)) ⊙ (Wp) |

            The first layer uses ordinary residual addition because it has no previous layer.
            Every later layer applies its formula to both attention and the FFN, with independent
            weights. Each α in variant 2 is a learned scalar initialized to 1.
        """),
        code("""
            from dataclasses import replace
            from base_model_research.config import DEFAULT_TOKENIZER, GATE_VARIANTS, Hyperparameters
            from base_model_research.search import load_trials

            trial = next(t for t in load_trials(REPO / "experiments/trials_seed42.json")["trials"]
                         if t["id"] == "trial_000")
            hp = Hyperparameters(**trial["hyperparameters"])
            settings = TrainConfig.load(REPO / "configs/training.yaml", microbatch_size=MICROBATCH_SIZE)
            proxy = ModelConfig.load(REPO / "configs/models/modified_main.yaml").at_width(1)
            models = [replace(proxy, family=name) for name in GATE_VARIANTS]
            with torch.device("meta"):
                counts = {m.family: parameter_count(ResearchLM(m, hp)) for m in models}
            print(f"Shared settings: {trial['id']}, seed {settings.seed}, microbatch {settings.microbatch_size}")
            print(json.dumps(trial["hyperparameters"], indent=2))
            for name, count in counts.items():
                print(f"{name}: {count:,} parameters, {count * settings.tokens_per_parameter:,} training tokens")
        """),
        code("""
            # Copy the shards needed by the largest variant to the Colab SSD.
            manifest = SAVED_DATA / "manifest.json"
            if not manifest.is_file():
                raise FileNotFoundError(f"Expected your prepared TinyLlama corpus at {manifest}.")
            if json.loads(manifest.read_text())["tokenizer"] != DEFAULT_TOKENIZER:
                raise ValueError(f"Expected the TinyLlama-tokenized FineWeb-Edu corpus at {SAVED_DATA}.")
            PROXY_DATA = stage_proxy_data(SAVED_DATA, DATA, max(counts.values()) * settings.tokens_per_parameter)
        """),
        code("""
            from contextlib import chdir
            from math import ceil
            from base_model_research.training import train

            def train_variant(model):
                output = RUNS / model.family / trial["id"]
                total = ceil(counts[model.family] * settings.tokens_per_parameter /
                             (settings.global_batch_size * settings.context_length))
                print(f"Checking saved results and initializing {model.family}…", flush=True)
                with chdir(REPO), tqdm(total=total, desc=model.family, unit="update", delay=1) as bar:
                    def show_update(label, unit, completed, target, detail=""):
                        bar.set_postfix_str(detail, refresh=False)
                        bar.update(completed - bar.n)

                    return train(model, hp, settings, PROXY_DATA, output,
                                 resume=(output / "run.json").is_file(),
                                 selection={"trial_id": trial["id"]}, progress=show_update)

            for model in models:
                result = train_variant(model)
                print(f"{model.family}: {result['status']} after {result['step']:,} completed updates.")
                if result["status"] == "diverged":
                    print(f"Update {result['failed_at_step']}: {result['failure_reason']}.")
                if result["status"] == "interrupted":
                    break
        """),
        markdown("""
            **Read the results.** A nonfinite training loss, gradient norm, or validation loss marks
            that variant as diverged. The next variant then starts. Compare final validation losses
            among completed runs. A loss near 10.37 is what uniform predictions give with this
            32,000-token vocabulary, so a finite loss alone can hide a model that learned very little.
            Watch the gradient norm in the progress bar. If it stays at zero while loss stays near
            10.37, the model may be stuck predicting every token with equal probability.

            Rerunning the training cell reuses completed and diverged results. An interrupted variant
            restarts from its seed. You can run the summary cell separately to inspect saved results.
        """),
        code("""
            import pandas as pd

            rows = []
            for model in models:
                folder = RUNS / model.family / trial["id"]
                path = folder / "result.json"
                result = json.loads(path.read_text()) if path.is_file() else {}
                metrics = folder / "metrics.jsonl"
                logged = metrics.read_text().splitlines() if result and metrics.is_file() else []
                last = json.loads(logged[-1]) if logged else {}
                rows.append({
                    "variant": model.family, "parameters": counts[model.family],
                    "status": result.get("status", "no result yet"),
                    "completed_updates": result.get("step"), "failed_at_update": result.get("failed_at_step"),
                    "failure_reason": result.get("failure_reason"), "training_tokens": result.get("consumed_tokens"),
                    "last_logged_gradient_norm": last.get("gradient_norm"),
                    "final_validation_loss": result.get("validation_loss"),
                })
            summary = pd.DataFrame(rows).convert_dtypes()
            summary_path = RUNS / "comparison.csv"
            temporary = summary_path.with_suffix(".csv.tmp")
            with run_lock(RUNS, blocking=True):
                summary.to_csv(temporary, index=False)
                temporary.replace(summary_path)
            print(f"Saved comparison: {summary_path}")
            summary
        """),
    ],
    proxy_controls=code("""
        MICROBATCH_SIZE = 16  # Sequences per GPU microbatch. Must divide 128.
    """),
    experiment="proxy_gate_variants",
)


def trial_000_proxy_cells(*, family, backbone, label, startup_message):
    return [
        code(f"""
            from dataclasses import replace
            from math import ceil
            from base_model_research.config import DEFAULT_TOKENIZER, Hyperparameters
            from base_model_research.search import load_trials

            trial = next(t for t in load_trials(REPO / "experiments/trials_seed42.json")["trials"]
                         if t["id"] == "trial_000")
            hp = Hyperparameters(**trial["hyperparameters"])
            model = replace(ModelConfig.load(REPO / "configs/models/{backbone}.yaml").at_width(1), family="{family}")
            settings = TrainConfig.load(REPO / "configs/training.yaml", microbatch_size=MICROBATCH_SIZE)
            with torch.device("meta"):
                budget = parameter_count(ResearchLM(model, hp)) * settings.tokens_per_parameter
            updates = ceil(budget / (settings.context_length * settings.global_batch_size))
            OUTPUT = RUNS / trial["id"]
            print(f"{{trial['id']}} · seed {{settings.seed}} · {{budget:,}} tokens · {{updates:,}} optimizer updates")
            print(json.dumps(trial["hyperparameters"], indent=2))
            print(f"Results folder: {{OUTPUT}}")
        """),
        code("""
            # Copy the proxy's training prefix and validation shards to the runtime SSD.
            manifest = SAVED_DATA / "manifest.json"
            if not manifest.is_file():
                raise FileNotFoundError(f"Expected the prepared TinyLlama corpus at {manifest}.")
            if json.loads(manifest.read_text())["tokenizer"] != DEFAULT_TOKENIZER:
                raise ValueError(f"Expected TinyLlama-tokenized FineWeb-Edu at {SAVED_DATA}.")
            PROXY_DATA = stage_proxy_data(SAVED_DATA, DATA, budget)
        """),
        code(f"""
            from contextlib import chdir
            from base_model_research.training import train

            print("{startup_message}", flush=True)
            with chdir(REPO), tqdm(total=updates, desc="{label} · trial 000", unit="update", delay=1) as bar:
                def show_update(label, unit, completed, total, detail=""):
                    bar.set_postfix_str(detail, refresh=False)
                    bar.update(completed - bar.n)

                result = train(model, hp, settings, PROXY_DATA, OUTPUT,
                               resume=(OUTPUT / "run.json").is_file(),
                               selection={{"trial_id": trial["id"]}}, progress=show_update)
            print(f"{{result['status']}} after {{result['step']:,}} completed updates.")
            if result.get("failure_reason"):
                print(f"Update {{result['failed_at_step']}}: {{result['failure_reason']}}")
        """),
    ]


notebook(
    "trial_000_residual_tanh_proxy.ipynb",
    "Trial 000 · modified proxy with a direct residual and tanh gate",
    [
        markdown("""
            Both attention and the FFN use **x + y + tanh(GELU(W₁x) ⊙ W₂p)**. Here y is the current
            sublayer output and p is the previous layer's output from the same kind of sublayer.
            In layer 1, p = x. Each sublayer has its own W₁ and W₂.

            This notebook trains one 13,362,624-parameter proxy on TinyLlama-tokenized FineWeb-Edu
            with trial 000's hyperparameters and seed 42. A full run uses 267,252,480 training targets
            and evaluates the held-out data 20 times. The first validation is at update 51.
        """),
        *trial_000_proxy_cells(
            family="residual_tanh",
            backbone="modified_main",
            label="Residual + tanh",
            startup_message="Initializing trial 000. Each update records all 112 gate matrices before clipping.",
        ),
        markdown("""
            **Inspect the run.** `gate_gradients.csv` stores one row per update and layer.
            The four columns give the RMS of the accumulated weight gradients before clipping.
            W₁ projects the current input and W₂ projects the previous output. The console prints
            examples from layers 1, 14, and 28 early in training. The heatmaps show every layer and update.

            Validation losses are saved to `metrics.jsonl` and printed as each evaluation finishes.
            The plot cell also works after an interruption. Rerunning training reuses a completed or
            diverged result. An interrupted proxy restarts from its seed and records a fresh trace.
        """),
        code("""
            import matplotlib.pyplot as plt
            from base_model_research.gate_gradients import plot_gate_training

            figure = plot_gate_training(OUTPUT)
            if figure is not None:
                plt.show()
        """),
    ],
    proxy_controls=code("""
        MICROBATCH_SIZE = 16  # Sequences per GPU microbatch. Choose a divisor of 128.
    """),
    experiment="proxy_residual_tanh",
)

notebook(
    "trial_000_previous_attention_relu_proxy.ipynb",
    "Trial 000 · ReLU proxy with previous-layer attention",
    [
        markdown(r"""
            This notebook trains one proxy with trial 000's hyperparameters and seed 42.
            Each attention sublayer computes $h_\ell = \operatorname{ReLU}(x_\ell + a_\ell + a_{\ell-1})$.
            Here $a_{\ell-1}$ is the preceding layer's projected attention output, with $a_0=0$.
            The FFN uses the standard SwiGLU and residual addition.

            The 28-layer proxy uses the standard backbone with FFN width 432, 16 query heads
            and 8 KV heads. It has 13,326,336 parameters and trains on 266,526,720 TinyLlama-tokenized
            FineWeb-Edu targets (20 per parameter), with 20 held-out validations.
        """),
        *trial_000_proxy_cells(
            family="previous_attention_relu",
            backbone="standard_proxy",
            label="Previous attention + ReLU",
            startup_message="Initializing the previous-attention ReLU proxy for trial 000.",
        ),
        code("""
            if result["validation_loss"] is not None:
                print(f"Final validation loss {result['validation_loss']:.4f}")
            print(f"Run result: {OUTPUT / 'result.json'}")
            print(f"Training and validation metrics: {OUTPUT / 'metrics.jsonl'}")
        """),
    ],
    proxy_controls=code("""
        MICROBATCH_SIZE = 16  # Sequences per GPU microbatch. Choose a divisor of 128.
    """),
    experiment="proxy_previous_attention_relu",
)

notebook(
    "trial_000_previous_attention_relu_with_alpha_proxy.ipynb",
    "Trial 000 · ReLU proxy with a learned weight on previous attention",
    [
        markdown("""
            This notebook trains one 28-layer proxy with trial 000's hyperparameters and seed 42.
            Each layer computes `h = relu(x + current_attention + alpha * previous_attention)`,
            followed by the standard SwiGLU FFN and its residual addition.

            Layers 2–28 each learn one scalar alpha, shared across every sequence, position and
            feature. Each alpha starts at zero and can become positive or negative. Layer 1 computes
            `relu(x + current_attention)` because it has no previous attention output.

            The notebook uses the TinyLlama-tokenized FineWeb-Edu corpus, trains on 20 tokens per
            parameter, and records all 27 alphas at each of 20 validations. Rerunning a completed
            trial displays its saved results. An interrupted proxy restarts from its original seed.
        """),
        *trial_000_proxy_cells(
            family="previous_attention_relu_with_alpha",
            backbone="standard_proxy",
            label="Previous attention + learned alpha",
            startup_message="Training trial 000 with a zero-initialized alpha in layers 2–28.",
        ),
        code("""
            # Show the layer weights from the latest completed validation.
            metrics_path = OUTPUT / "metrics.jsonl"
            latest = None
            if metrics_path.is_file():
                with metrics_path.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if "alpha_by_layer" in row:
                            latest = row
            if latest is None:
                print("The run has no saved validation yet.")
            else:
                print(f"Validation loss {latest['validation_loss']:.4f} at update {latest['step']:,}")
                print("Layer   Learned alpha")
                for layer, alpha in latest["alpha_by_layer"].items():
                    print(f"{int(layer):>5}   {alpha:+.6f}")
                print(f"All validation losses and layer weights: {metrics_path}")
        """),
    ],
    proxy_controls=code("""
        MICROBATCH_SIZE = 16  # Sequences per GPU microbatch. Choose a divisor of 128.
    """),
    experiment="proxy_previous_attention_relu_with_alpha",
)

MAIN_EXPERIMENT = "standard_vs_modified2_160m"
for filename, label, family, winner_folder in (
    ("04_train_standard_main.ipynb", "Standard", "standard", "standard/followup"),
    ("05_train_modified_main.ipynb", "Modified2", "modified2", "modified2"),
):
    winner = json.loads((ROOT / "results/proxy" / winner_folder / "best_hparams.json").read_text())
    write_notebook(
        filename,
        [
            markdown(
                f"# Train the ~158M {label} model with μP\n\n"
                f"Run All on a RunPod or Colab GPU. Transfer `{winner['trial_id']}` "
                f"(proxy validation loss {winner['validation_loss']:.4f}) from width 144 to 576. "
                "The notebook includes the selected settings. Colab uses the prepared Drive corpus "
                "when available. RunPod can download the corpus from Hugging Face. For checkpoint "
                "backups, set HF_TOKEN to a token with write access to your personal model repository."
                + (
                    "\n\nLayers 2–28 learn separate, zero-initialized attention and FFN scalars. "
                    "The attention residual is `h = x + current_attention + alpha_attn * previous_attention`. "
                    "The FFN residual is `output = h + current_ffn + alpha_ffn * previous_ffn`. "
                    "Layer 1 uses the standard residuals."
                    if family == "modified2"
                    else ""
                )
            ),
            hub_proxy_storage(MAIN_EXPERIMENT, data_folder="fineweb_edu_tinyllama"),
            code("""
                MICROBATCH_SIZE = 4  # Sequences per microbatch on a new run; global batch size is 128.
                UPLOAD_TO_HF = True  # Also back up every validation checkpoint to a private model repository.
            """),
            code(
                (ROOT / "scripts/colab_setup.py").read_text()
                + "\nREPO = setup_colab(WORKSPACE, RUNS, benchmark=False)\n"
                + 'sys.path.insert(0, str(REPO / "src"))\n'
                + "from base_model_research.progress import run_with_progress\n\n"
                + (ROOT / "scripts/hub_checkpoints.py").read_text()
            ),
            code(
                f"selected = {pformat(winner, width=100, sort_dicts=False)}\n"
                + textwrap.dedent(f"""
                    from dataclasses import asdict
                    import yaml
                    from base_model_research.config import ModelConfig, dump_json
                    from base_model_research.storage import run_lock

                    OUTPUT = RUNS / "main" / "{family}"
                    inputs = RUNS / "selections" / "{family}"
                    WINNER = inputs / "best_hparams.json"
                    MODEL = inputs / "main.yaml"
                    main_model = ModelConfig(**selected["model"]).at_width(4)
                    with run_lock(inputs, blocking=True):
                        dump_json(WINNER, selected)
                        pending_model = inputs / "main.yaml.tmp"
                        pending_model.write_text(yaml.safe_dump(asdict(main_model)))
                        pending_model.replace(MODEL)
                    print(f"Transferring {{selected['family']}} {{selected['trial_id']}} with μP.")
                    print(selected["hyperparameters"])
                    print("Checkpoint folder:", OUTPUT / "checkpoints")
                """)
            ),
            code("""
                from getpass import getpass
                from huggingface_hub import HfApi, get_token, snapshot_download

                drive_data = storage / "data" / "fineweb_edu_tinyllama"
                have_local = (DATA / "manifest.json").is_file()
                have_drive = USE_GOOGLE_DRIVE and (drive_data / "manifest.json").is_file()
                if UPLOAD_TO_HF or not (have_local or have_drive):
                    api = HfApi(token=get_token() or getpass("Hugging Face token (hidden): "))
                    owner = api.whoami()["name"]
                if UPLOAD_TO_HF:
                    HF_CHECKPOINT_REPO = f"{owner}/bmr-main-checkpoints"
                    print("Checkpoint backup:", f"https://huggingface.co/{HF_CHECKPOINT_REPO}")
                if have_local:
                    data_args = ["--data", DATA]
                elif have_drive:
                    data_args = ["--data", drive_data, "--cache-dir", DATA.parent / "cached_shards"]
                else:
                    corpus = snapshot_download(repo_id=f"{owner}/bmr-fineweb-edu-tinyllama", repo_type="dataset",
                                               token=api.token, cache_dir=DATA.parent / "hf_main_corpus")
                    data_args = ["--data", corpus]
                print("Training corpus:", data_args[1])
            """),
            markdown(
                "Train from scratch on 20 tokens per parameter. Each of the 20 validations saves the "
                "weights and optimizer state, including after the final update. Allow about 38 GB of "
                "persistent storage per model plus about 13 GB for the shared corpus. Rerun on the "
                "same volume to resume from the latest validation checkpoint. With UPLOAD_TO_HF enabled, "
                "leave this cell running until the final upload finishes. Each checkpoint is about 1.9 GB."
            ),
            code("""
                from contextlib import nullcontext

                record = OUTPUT / "run.json"
                command = [sys.executable, "-u", "-m", "base_model_research.cli", "train",
                           "--model", str(MODEL), "--hyperparameters", str(WINNER), *map(str, data_args),
                           "--output", str(OUTPUT), "--progress-events"]
                if record.is_file():
                    saved_training = json.loads(record.read_text())["training"]
                    command.extend(["--resume", "--microbatch-size", str(saved_training["microbatch_size"])])
                    if saved_training["activation_checkpointing"]:
                        command.append("--activation-checkpointing")
                else:
                    command.extend(["--microbatch-size", str(MICROBATCH_SIZE)])
                print("Starting training. The progress bar shows completed optimizer updates.", flush=True)
                backup = upload_checkpoints_during_training(api, HF_CHECKPOINT_REPO, OUTPUT) if UPLOAD_TO_HF else nullcontext()
                with backup:
                    run_with_progress(command, cwd=REPO)
            """),
        ],
        {"accelerator": "GPU", "colab": {"name": filename}},
    )

notebook(
    "time_standard_main.ipynb",
    "Time one standard 158M training run",
    [
        markdown(
            "Uses your existing `My Drive/bmr/data/fineweb_edu` upload. Colab reads its Qwen tokens "
            "and converts documents to TinyLlama tokens in small groups as training needs them. "
            "It draws one of the 32 hyperparameter combinations and trains on 3,156,295,680 targets "
            "(20 per parameter). You can run it before the proxy searches. The tqdm bar estimates "
            "the remaining time from completed optimizer updates. Give it several updates to settle. "
            "Validation and Drive writes can add time beyond the early estimate."
        ),
        code("""
            import random
            import sys

            sys.path.insert(0, str(REPO / "src"))
            from base_model_research.config import Hyperparameters, ModelConfig, TrainConfig
            from base_model_research.search import load_trials

            DRAW_SEED = 42  # The same seed selects the same hyperparameters when you reopen Colab.
            trials = load_trials(REPO / "experiments/trials_seed42.json")["trials"]
            trial = random.Random(DRAW_SEED).choice(trials)
            model = ModelConfig.load(REPO / "configs/models/standard_main.yaml")
            hp = Hyperparameters(**trial["hyperparameters"])
            output = RUNS / trial["id"]
            record = output / "run.json"
            profile = RUNS.parent / "standard_vs_gated_160m_tinyllama" / "standard_main_profile.json"
            if record.is_file():
                settings = TrainConfig.from_record(json.loads(record.read_text())["training"])
            else:
                memory = json.loads(profile.read_text())["training"] if profile.is_file() else {}
                settings = TrainConfig.load(REPO / "configs/training.yaml",
                                            microbatch_size=memory.get("microbatch_size"),
                                            activation_checkpointing=memory.get("activation_checkpointing"))

            print(f"Selected {trial['id']} with a microbatch of {settings.microbatch_size} sequences.")
            print(json.dumps(trial["hyperparameters"], indent=2))
            print(f"Timing run folder: {output}")
        """),
        markdown(
            "You can stop the next cell once you have a time estimate, or leave it running to finish. "
            "Each of the 20 validations saves weights and optimizer state to the timing run folder "
            "(about 38 GB total for a full run). Rerunning resumes from the latest completed save. "
            "Before the first save, it restarts from the original seed."
        ),
        code("""
            from contextlib import chdir, ExitStack
            from functools import partial
            from base_model_research.timing_data import timing_corpora
            from base_model_research.training import train
            from tqdm.auto import tqdm

            def train_one_model():
                if not (SAVED_DATA / "manifest.json").is_file():
                    raise FileNotFoundError(f"Expected the original FineWeb-Edu upload at {SAVED_DATA / 'manifest.json'}.")
                cache = DATA.parent / "cached_shards" if DATA != SAVED_DATA else None
                with chdir(REPO), ExitStack() as display:
                    bar = None

                    def show_update(label, unit, completed, total, detail=""):
                        nonlocal bar
                        if bar is None:
                            bar = display.enter_context(tqdm(desc=label, unit=unit, initial=completed, total=total))
                        bar.set_postfix_str(detail, refresh=False)
                        bar.update(completed - bar.n)

                    return train(model, hp, settings, SAVED_DATA, output, resume=record.is_file(),
                                 selection={"method": "random", "trial_id": trial["id"]},
                                 progress=show_update, cache_dir=cache,
                                 adapt_corpora=partial(timing_corpora, run_dir=output))

            print(f"Reading {SAVED_DATA}. The ETA includes on-demand data conversion.", flush=True)
            result = train_one_model()
            print(f"Run {result['status']} at update {result['step']:,}.")
        """),
    ],
    experiment="standard_158m_timing_fineweb_edu",
    data_folder="fineweb_edu",
)

notebook(
    "06_benchmarks.ipynb",
    "Compare our two main models and three pretrained references",
    [
        markdown(
            "Uses the final validation checkpoint from each completed main run. "
            "Initial config: zero-shot on all seven tasks, LAMBADA OpenAI variant, context cap 2048, "
            "base completion formatting. Each reference uses its own tokenizer. Change settings before "
            "starting the comparison and keep them identical across models. Existing model/task results "
            "are reused only when their identities and settings match."
        ),
        code("""
        # Use 10 for a quick check or None for the full benchmarks. Results are stored separately.
        LIMIT = None
        main_runs = RUNS.parent / "standard_vs_modified2_160m" / "main"
        for family, notebook_number in (("standard", "04"), ("modified2", "05")):
            result = main_runs / family / "result.json"
            if not result.is_file() or json.loads(result.read_text())["status"] != "complete":
                raise RuntimeError(f"Finish notebook {notebook_number} to benchmark the {family} main model.")
        OUTPUT = RUNS / ("benchmarks_debug" if LIMIT is not None else "benchmarks")
        options = ["--limit", LIMIT] if LIMIT is not None else []
        run("environment", "--output", RUNS / "environment.benchmark.json")
        run("benchmark", "--standard", main_runs / "standard" / "checkpoints",
            "--modified2", main_runs / "modified2" / "checkpoints",
            "--tokenizer", SAVED_DATA / "tokenizer", "--output", OUTPUT, *options)
        print((OUTPUT / "comparison.csv").read_text())
    """),
    ],
    benchmark=True,
    experiment=MAIN_EXPERIMENT + "_evaluation",
)
