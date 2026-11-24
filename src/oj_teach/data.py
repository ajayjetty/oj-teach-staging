"""Pin a dataset to exact files, then download and verify each one."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .preprocess import BadImage, decode, original_size
from .task import Task, read_json, write_json

API = "https://data.mendeley.com/public-api/datasets/{id}"
USER_AGENT = "oj-teach-dataset-fetch"
Downloader = Callable[[str], bytes]


def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def manifest_from_record(task: Task, record: dict[str, Any]) -> dict[str, Any]:
    """Keep only the task's two class folders, with a hash for every file."""
    dataset = task.config["dataset"]
    if record["data_licence"]["short_name"] != dataset["license"]:
        raise ValueError(
            f"License changed: the record says {record['data_licence']['short_name']}, "
            f"the task expects {dataset['license']}."
        )
    negative, positive = task.labels
    folders = {dataset["positive_folder_id"]: positive, dataset["negative_folder_id"]: negative}
    files = [
        {
            "file_id": item["id"],
            "filename": item["filename"],
            "label": folders[item["folder_id"]],
            "sha256": item["content_details"]["sha256_hash"],
            "size": item["size"],
            "url": item["content_details"]["download_url"],
        }
        for item in record["files"]
        if item["folder_id"] in folders
    ]
    files.sort(key=lambda entry: entry["file_id"])
    return {
        "doi": dataset["doi"],
        "license": record["data_licence"]["short_name"],
        "license_url": record["data_licence"]["url"],
        "version": record["version"],
        "files": files,
    }


def build_manifest(task: Task, get: Downloader = http_get) -> dict[str, Any]:
    dataset = task.config["dataset"]
    # The latest-version record is the only listing that is not capped at 1,000 files.
    record = json.loads(get(API.format(id=dataset["mendeley_id"])))
    if record["version"] != dataset["version"]:
        raise ValueError(f"The dataset is now version {record['version']}, the task pins {dataset['version']}.")
    for folder_key, count_key in (("positive_folder_id", "positive_files"), ("negative_folder_id", "negative_files")):
        listed = sum(1 for item in record["files"] if item["folder_id"] == dataset[folder_key])
        if listed != dataset[count_key]:
            raise ValueError(f"Expected {dataset[count_key]} files for {count_key}, the repository listed {listed}.")
    manifest = manifest_from_record(task, record)
    write_json(task.manifest_path, manifest)
    return manifest


def fetch_one(task: Task, entry: dict[str, Any], get: Downloader) -> dict[str, Any]:
    """Download one file, verify its hash, store a small copy. Returns its record."""
    base = {"file_id": entry["file_id"], "label": entry["label"], "sha256": entry["sha256"]}
    target = task.images_dir / f"{entry['sha256']}.png"
    sidecar = target.with_suffix(".json")
    if target.exists() and sidecar.exists():
        return {**base, **read_json(sidecar), "status": "ok"}
    try:
        data = get(entry["url"])
    except OSError as error:
        return {**base, "status": "download_failed", "detail": str(error)}
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        return {**base, "status": "hash_mismatch"}
    try:
        width, height = original_size(data)
        image = decode(data, task.image_size)
    except BadImage as error:
        return {**base, "status": "unreadable", "detail": str(error)}
    facts = {"width": width, "height": height, "bytes": len(data)}
    image.save(target, format="PNG")
    write_json(sidecar, facts)
    return {**base, **facts, "status": "ok"}


def fetch(task: Task, get: Downloader = http_get, workers: int = 3) -> dict[str, Any]:
    """Fetch every manifest file. Every failure is listed in the report."""
    manifest = read_json(task.manifest_path)
    task.images_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda entry: fetch_one(task, entry, get), manifest["files"]))
    failed = [record for record in records if record["status"] != "ok"]
    report = {"total": len(records), "ok": len(records) - len(failed), "failed": failed, "records": records}
    write_json(task.fetch_report_path, report)
    return report
