import modal

app = modal.App("sft-experiment")

# --- Volumes ---
hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("sft-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("sft-runs", create_if_missing=True)

# --- Image ---
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uv")
    .add_local_dir(
        ".",
        remote_path="/app",
        condition=lambda path: (
            ".venv" not in path
            and "__pycache__" not in path
            and ".git" not in path
            and "wandb/" not in path
            and "checkpoints/" not in path
        ),
    )
    .run_commands(
        "cd /app && uv sync --frozen",
        gpu="A100-80GB",
    )
)

DATA_MOUNT = "/data"
HF_MOUNT = "/hf-cache"
RUNS_MOUNT = "/runs"


@app.function(
    image=image,
    volumes={DATA_MOUNT: data_vol},
    timeout=600,
)
def download_intellect_data():
    """Download full Intellect dataset from HF and save as Arrow format (train/dev/test)."""
    import os
    os.environ["HF_HOME"] = "/tmp/hf"

    from datasets import load_dataset

    for split in ["train", "test"]:
        print(f"Downloading PrimeIntellect/INTELLECT-MATH-SFT-Data split={split}...")
        ds = load_dataset("PrimeIntellect/INTELLECT-MATH-SFT-Data", split=split)
        print(f"  {len(ds)} examples")
        out_path = f"{DATA_MOUNT}/intellect_math_full/{split}"
        ds.save_to_disk(out_path)
        print(f"  Saved to {out_path}")

    data_vol.commit()
    print("Done! Volume committed.")


@app.function(
    image=image,
    gpu="A100-80GB:2",
    volumes={
        DATA_MOUNT: data_vol,
        HF_MOUNT: hf_cache_vol,
        RUNS_MOUNT: runs_vol,
    },
    secrets=[modal.Secret.from_name("wandb")],
    timeout=4 * 3600,
)
def train_sft(
    max_examples: int = 128,
    lr: float = 1e-5,
    batch_size: int = 32,
    gradient_accumulation_steps: int = 4,
    n_sft_steps: int = 200,
    eval_interval: int = 50,
    use_full_dataset: bool = False,
):
    import subprocess
    import os

    os.chdir("/app")
    os.environ["HF_HOME"] = HF_MOUNT

    if use_full_dataset:
        intellect_path = f"{DATA_MOUNT}/intellect_math_full/train"
        intellect_test_path = f"{DATA_MOUNT}/intellect_math_full/test"
        max_examples = 0
    else:
        intellect_path = "data/intellect_math_train_dev_test/train"
        intellect_test_path = "data/intellect_math_train_dev_test/test"

    output_dir = f"{RUNS_MOUNT}/sft_N{max_examples}"

    cmd = [
        "uv", "run", "python", "-m", "student.SFT_experiment",
        "--max-examples", str(max_examples),
        "--lr", str(lr),
        "--batch-size", str(batch_size),
        "--gradient-accumulation-steps", str(gradient_accumulation_steps),
        "--n-sft-steps", str(n_sft_steps),
        "--eval-interval", str(eval_interval),
        "--intellect-path", intellect_path,
        "--intellect-test-path", intellect_test_path,
        "--output-dir", output_dir,
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd="/app")

    runs_vol.commit()

    if result.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {result.returncode}")

    print(f"Done! Checkpoints saved to volume at {output_dir}")


@app.local_entrypoint()
def main(
    max_examples: int = 128,
    lr: float = 1e-5,
    batch_size: int = 32,
    grad_accum: int = 4,
    n_steps: int = 200,
    eval_interval: int = 50,
    full: bool = False,
    download_data: bool = False,
):
    if download_data:
        print("Downloading full Intellect dataset to volume...")
        download_intellect_data.remote()
        return

    print(f"Launching SFT: N={max_examples}, lr={lr}, bs={batch_size}, steps={n_steps}")
    train_sft.remote(
        max_examples=max_examples,
        lr=lr,
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        n_sft_steps=n_steps,
        eval_interval=eval_interval,
        use_full_dataset=full,
    )
