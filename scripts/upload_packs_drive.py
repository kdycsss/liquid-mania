"""Resumable multi-worker Google Drive uploader for Liquid-Mania raw .tar packs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

PACK_RE = re.compile(r"^pack_(\d+)\.tar$")


def _gdrive_bin() -> str:
    found = shutil.which("gdrive")
    if not found:
        raise FileNotFoundError("`gdrive` CLI not found on PATH.")
    return found


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def list_drive_files(folder_id: str) -> set[str]:
    """Return existing filenames inside a Google Drive folder via `gdrive readonly ls`."""
    res = subprocess.run(
        [_gdrive_bin(), "readonly", "ls", folder_id, "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    raw = (res.stdout or "").strip()
    if not raw:
        return set()
    items = json.loads(raw)
    return {str(item["name"]) for item in items if isinstance(item, dict) and "name" in item}


def _upload_one(filepath: Path, folder_id: str, retries: int = 3) -> dict[str, Any]:
    size_mb = filepath.stat().st_size / (1024.0 * 1024.0)
    last_err = ""
    for attempt in range(1, retries + 1):
        t0 = time.monotonic()
        print(f"[{_ts()}] [START] {filepath.name} ({size_mb:.1f} MB) attempt {attempt}/{retries}", flush=True)
        res = subprocess.run(
            [_gdrive_bin(), "mutate", "upload", str(filepath), "--parent", folder_id],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        elapsed = max(0.01, time.monotonic() - t0)
        if res.returncode == 0:
            speed = size_mb / elapsed
            print(
                f"[{_ts()}] [DONE]  {filepath.name} ({size_mb:.1f} MB) in {elapsed:.1f}s ({speed:.2f} MB/s)",
                flush=True,
            )
            return {"file": filepath.name, "ok": True, "size_mb": round(size_mb, 2), "sec": round(elapsed, 2)}

        last_err = (res.stderr or res.stdout or f"exit={res.returncode}").strip()
        if attempt < retries:
            backoff = min(30, 5 * (3 ** (attempt - 1)))
            print(f"[{_ts()}] [RETRY] {filepath.name} failed ({last_err}); sleeping {backoff}s", flush=True)
            time.sleep(backoff)

    print(f"[{_ts()}] [ERROR] {filepath.name} failed after {retries} attempts: {last_err}", flush=True)
    return {"file": filepath.name, "ok": False, "error": last_err}


def discover_ready_files(pack_dir: Path, watch: bool) -> tuple[list[Path], bool]:
    """Return sealed files eligible for upload and whether packing has completed."""
    summary_path = pack_dir / "upload_summary.json"
    summary_exists = summary_path.exists()

    indexed_packs: list[tuple[int, Path]] = []
    for p in pack_dir.glob("pack_*.tar"):
        m = PACK_RE.match(p.name)
        if m:
            indexed_packs.append((int(m.group(1)), p))
    indexed_packs.sort(key=lambda item: item[0])

    if not watch or summary_exists:
        ready = [p for _, p in indexed_packs]
        if summary_exists:
            ready.append(summary_path)
        return ready, True

    # Streaming watch mode: pack_NNN.tar is sealed once pack_{NNN+1}.tar exists on disk
    existing_indices = {idx for idx, _ in indexed_packs}
    ready = [p for idx, p in indexed_packs if (idx + 1) in existing_indices]
    return ready, False


def upload_packs(
    pack_dir: Path,
    folder_id: str,
    workers: int = 4,
    watch: bool = False,
    retries: int = 3,
    poll_interval_sec: float = 10.0,
) -> dict[str, Any]:
    """Upload sealed .tar bundles and upload_summary.json to Google Drive in parallel."""
    pack_dir = Path(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    uploaded_names = list_drive_files(folder_id)
    print(f"[{_ts()}] Existing files in Drive folder {folder_id}: {len(uploaded_names)}", flush=True)

    seen_or_submitted: set[str] = set(uploaded_names)
    results: list[dict[str, Any]] = []
    in_flight: dict[Future[dict[str, Any]], str] = {}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while True:
            ready_files, done_packing = discover_ready_files(pack_dir, watch=watch)
            for fpath in ready_files:
                if fpath.name in seen_or_submitted:
                    if fpath.name in uploaded_names:
                        # Log skipped only once when first noticed
                        uploaded_names.discard(fpath.name)
                        print(f"[{_ts()}] [SKIP]  {fpath.name} already in Drive", flush=True)
                    continue
                seen_or_submitted.add(fpath.name)
                fut = pool.submit(_upload_one, fpath, folder_id, retries)
                in_flight[fut] = fpath.name

            # Reap finished futures
            finished = [fut for fut in list(in_flight) if fut.done()]
            for fut in finished:
                in_flight.pop(fut)
                results.append(fut.result())

            if done_packing and not in_flight:
                # Re-check once after queue drains in case files landed simultaneously with summary
                ready_final, _ = discover_ready_files(pack_dir, watch=False)
                new_left = [f for f in ready_final if f.name not in seen_or_submitted]
                if not new_left:
                    break
                for fpath in new_left:
                    seen_or_submitted.add(fpath.name)
                    in_flight[pool.submit(_upload_one, fpath, folder_id, retries)] = fpath.name

            time.sleep(2.0 if in_flight else poll_interval_sec)

    final_drive_names = list_drive_files(folder_id)
    failed = [r["file"] for r in results if not r.get("ok", False)]
    summary = {
        "folder_id": folder_id,
        "uploaded_count": sum(1 for r in results if r.get("ok", False)),
        "failed_files": failed,
        "drive_total_files": len(final_drive_names),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel resumable uploader to Google Drive raw_packs folder.")
    parser.add_argument("--pack-dir", type=Path, default=Path(r"E:\liquid_mania_colab_upload"))
    parser.add_argument("--folder-id", type=str, required=True, help="Target Google Drive folder ID.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent gdrive upload workers.")
    parser.add_argument("--watch", action="store_true", help="Watch pack-dir while pack_for_colab runs.")
    parser.add_argument("--retries", type=int, default=3, help="Retry count per file.")
    args = parser.parse_args()

    summary = upload_packs(
        pack_dir=args.pack_dir,
        folder_id=args.folder_id,
        workers=args.workers,
        watch=args.watch,
        retries=args.retries,
    )
    if summary["failed_files"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
