"""打印日志解析结果，用来校准 aiplayer/perception/logtail.py 里的 PATTERNS。

第一件该做的事：进 VRChat，让别人在公屏打一句话，然后跑
    python tools/log_probe.py --raw --seconds 120
把真实的聊天行格式找出来，如果和内置正则不匹配，改 PATTERNS 就行。
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiplayer.config import load_config  # noqa: E402
from aiplayer.perception.logtail import newest_log, tail_events  # noqa: E402


async def _run(config_path: str | None, raw: bool, seconds: float, start_at_end: bool) -> None:
    cfg = load_config(config_path)
    perception = dataclasses.replace(cfg.perception, start_at_end=start_at_end)
    path = newest_log(perception.log_path)
    print(f"日志目录：{perception.log_path}")
    print(f"正在读：{path.name if path else '（没找到 output_log_*.txt）'}")
    print("-" * 60)

    async def consume() -> None:
        async for event in tail_events(perception, include_raw=raw):
            if event.kind == "raw":
                print(f"[raw ] {event.raw}")
            else:
                print(f"[{event.kind:12}] {event}")

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(task, timeout=seconds)
    except (TimeoutError, asyncio.TimeoutError):
        pass
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="VRChat 日志探针")
    parser.add_argument("--config", default=None)
    parser.add_argument("--raw", action="store_true", help="连认不出来的行也打印")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--from-start", action="store_true", help="从头读，而不是只看新行")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    asyncio.run(_run(args.config, args.raw, args.seconds, not args.from_start))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
