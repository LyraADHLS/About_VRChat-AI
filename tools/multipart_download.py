"""Download a large HTTP file using parallel byte ranges."""

from __future__ import annotations

import argparse
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def download_part(
    url: str,
    path: Path,
    start: int,
    end: int,
    stop: threading.Event,
    progress: list[int],
    lock: threading.Lock,
    total: int,
) -> None:
    expected = end - start + 1
    for attempt in range(6):
        have = path.stat().st_size if path.exists() else 0
        if have >= expected:
            return
        if stop.is_set():
            raise RuntimeError("download cancelled")
        headers = {"Range": f"bytes={start + have}-{end}"}
        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(20, 120),
                allow_redirects=True,
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(
                        f"server ignored byte range: HTTP {response.status_code}"
                    )
                mode = "ab" if have else "wb"
                with path.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if stop.is_set():
                            raise RuntimeError("download cancelled")
                        if chunk:
                            handle.write(chunk)
                            with lock:
                                progress[0] += len(chunk)
                                if int(time.monotonic()) % 3 == 0:
                                    print(
                                        f"\r{progress[0] / total:6.1%}  "
                                        f"{progress[0] / 1024**2:8.1f} MiB",
                                        end="",
                                        flush=True,
                                    )
            if path.stat().st_size == expected:
                return
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(f"incomplete part: {path}")


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(args.url, allow_redirects=True, timeout=(20, 60))
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    final_url = head.url
    workers = max(1, min(args.workers, 16))
    segment = (size + workers - 1) // workers
    part_dir = args.output.with_name(args.output.name + ".parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for index in range(workers):
        start = index * segment
        end = min(size - 1, start + segment - 1)
        if start > end:
            break
        parts.append((index, start, end, part_dir / f"{index:02d}.part"))

    stop = threading.Event()
    progress = [
        sum(path.stat().st_size for _, _, _, path in parts if path.exists())
    ]
    lock = threading.Lock()
    try:
        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            futures = {
                pool.submit(
                    download_part,
                    final_url,
                    path,
                    start,
                    end,
                    stop,
                    progress,
                    lock,
                    size,
                ): (index, end - start + 1)
                for index, start, end, path in parts
            }
            while futures:
                for future in as_completed(tuple(futures)):
                    future.result()
                    del futures[future]
                time.sleep(0.2)
        print()
        with args.output.open("wb") as target:
            for _, _, _, path in parts:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        if args.output.stat().st_size != size:
            raise RuntimeError("assembled file size mismatch")
        shutil.rmtree(part_dir)
        print(f"saved: {args.output} ({size / 1024**3:.2f} GiB)")
    except BaseException:
        stop.set()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
