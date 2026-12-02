"""Download the model, the datasets and lcb_runner at the revisions pinned in the config."""

import argparse
import pathlib
import subprocess

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def fetch_model(model: dict) -> None:
    path = snapshot_download(model["repo"], revision=model["revision"])
    print(f"model    {model['repo']}@{model['revision'][:12]} -> {path}")


def fetch_dataset(name: str, dataset: dict) -> None:
    target_directory = REPO_ROOT / "data" / "raw" / name
    for file_name in dataset["files"]:
        path = hf_hub_download(
            dataset["repo"],
            file_name,
            repo_type="dataset",
            revision=dataset["revision"],
            local_dir=target_directory,
        )
        print(f"dataset  {dataset['repo']}@{dataset['revision'][:12]} {file_name} -> {path}")


def git(directory: pathlib.Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(directory), *arguments], check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def checked_out_commit(directory: pathlib.Path) -> str:
    # A fresh clone directory has no HEAD yet, so this query may fail and then means "nothing".
    completed = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"],
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def fetch_lcb_runner(source: dict) -> None:
    directory = REPO_ROOT / "third_party" / "LiveCodeBench"
    if not (directory / ".git").exists():
        directory.mkdir(parents=True, exist_ok=True)
        git(directory, "init", "--quiet")
        git(directory, "remote", "add", "origin", source["url"])
    if checked_out_commit(directory) != source["commit"]:
        git(directory, "fetch", "--quiet", "--depth", "1", "origin", source["commit"])
        git(directory, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    print(f"source   lcb_runner@{checked_out_commit(directory)[:12]} -> {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "pilot.yaml"))
    arguments = parser.parse_args()
    with open(arguments.config) as handle:
        config = yaml.safe_load(handle)

    fetch_lcb_runner(config["lcb_runner"])
    for name, dataset in config["data"].items():
        fetch_dataset(name, dataset)
    fetch_model(config["model"])


if __name__ == "__main__":
    main()
