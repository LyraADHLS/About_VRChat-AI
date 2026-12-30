"""听 VRChat 发出来的 OSC，用来确认参数名、看 /avatar/change 和嘴型参数。

用法：
    python tools/osc_probe.py                 # 全部打印
    python tools/osc_probe.py --filter parameters   # 只看 /avatar/parameters/*
    python tools/osc_probe.py --port 9001
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiplayer.osc import decode_message  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="VRChat OSC 探针")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--filter", default="", help="只打印地址里包含这段文字的包")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((args.host, args.port))
    except OSError as exc:
        print(f"绑定 {args.host}:{args.port} 失败：{exc}")
        print("（VRChat 的 OSCQuery 用 TCP 9001，不冲突；如果这里被占，请先关掉占用的程序）")
        return 1

    print(f"正在监听 {args.host}:{args.port}，Ctrl+C 退出")
    try:
        while True:
            data, addr = sock.recvfrom(4096)
            try:
                address, values = decode_message(data)
            except Exception as exc:
                print(f"[脏包] {addr} {exc}")
                continue
            if args.filter and args.filter not in address:
                continue
            print(f"{address} {values}")
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
