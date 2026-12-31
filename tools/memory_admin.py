"""Inspect and manage the AI's local long-term memory."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aiplayer.config import load_config
from aiplayer.memory.store import MemoryStore


def _stamp(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def _source_label(source: object) -> str:
    value = str(source)
    if value.startswith("reflection:"):
        return "AI 自我反思"
    if value.startswith("turns:"):
        return f"AI 整理（{value.removeprefix('turns:')}）"
    if value.startswith("bai:"):
        return "AI 自主认知"
    if value in {"user statement", "test conversation"}:
        return "用户陈述"
    if value in {"project configuration", "user request"}:
        return "项目配置"
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="AI 长期记忆管理")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="显示记忆数量和数据库路径")
    facts = sub.add_parser("facts", help="列出长期事实")
    facts.add_argument("--query", default="")
    facts.add_argument("--all", action="store_true", help="包含已软遗忘的认知")

    episodes = sub.add_parser("episodes", help="列出带 episode_id 的原始经历")
    episodes.add_argument("--limit", type=int, default=20)
    episodes.add_argument(
        "--all",
        action="store_true",
        help="包含已软遗忘的经历",
    )

    forget_episode = sub.add_parser(
        "forget-episode",
        help="按 episode_id 软遗忘一段原始经历",
    )
    forget_episode.add_argument("episode_id")

    restore_episode = sub.add_parser(
        "restore-episode",
        help="恢复一段已软遗忘的原始经历",
    )
    restore_episode.add_argument("episode_id")

    threads = sub.add_parser("threads", help="查看未完成的话题")
    threads.add_argument("--limit", type=int, default=20)
    threads.add_argument("--all", action="store_true")

    close_thread = sub.add_parser("close-thread", help="关闭一个未完成话题")
    close_thread.add_argument("thread_key")

    remember = sub.add_parser("remember", help="新增或更新一条长期事实")
    remember.add_argument("key")
    remember.add_argument("value")
    remember.add_argument("--source", default="manual")
    remember.add_argument("--confidence", type=float, default=0.95)
    remember.add_argument("--kind", default="preference")

    forget = sub.add_parser("forget", help="删除一条长期事实")
    forget.add_argument("key")

    protect = sub.add_parser("protect", help="把一条认知设为 AI 不可修改")
    protect.add_argument("key")

    unprotect = sub.add_parser("unprotect", help="解除一条认知的修改保护")
    unprotect.add_argument("key")

    versions = sub.add_parser("versions", help="查看认知修改历史")
    versions.add_argument("key", nargs="?")
    versions.add_argument("--limit", type=int, default=50)

    search = sub.add_parser("search", help="检索旧对话")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=10)

    export = sub.add_parser("export", help="导出全部对话为 JSONL")
    export.add_argument("path", type=Path)

    snapshot = sub.add_parser("snapshot", help="导出可直接阅读的 Markdown 快照")
    snapshot.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=ROOT / "memory" / "exports" / "memory-snapshot.md",
    )
    snapshot.add_argument(
        "--include-context",
        action="store_true",
        help="同时导出当前滚动工作上下文；不属于长期记忆",
    )
    self_history = sub.add_parser("self", help="查看 AI 当前自我与版本历史")
    self_history.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()
    cfg = load_config(args.config)
    store = MemoryStore(cfg.memory.db_file)
    try:
        if args.command == "stats":
            values = store.stats()
            room_notes = sum(bool(str(f["room_note"]).strip()) for f in store.context_facts())
            print(f"database={cfg.memory.db_file}")
            print(
                f"turns={values['turns']} facts={values['facts']} "
                f"pending_turns={store.pending_turn_count()} room_notes={room_notes} "
                f"forgotten_episodes={values['forgotten_episodes']} "
                f"forgotten_facts={values['forgotten_facts']} "
                f"fact_versions={values['fact_versions']} "
                f"summaries={values['summaries']} "
                f"open_threads={values['open_threads']} "
                f"self_versions={values['self_versions']}"
            )
        elif args.command == "facts":
            for fact in store.list_facts(include_inactive=args.all):
                if args.query and args.query not in (
                    str(fact["key"]) + str(fact["value"])
                ):
                    continue
                protection = "protected" if fact["locked"] else "editable"
                state = "active" if fact["active"] else "forgotten"
                print(
                    f"{fact['key']}: {fact['value']} "
                    f"(source={fact['source']}, confidence={fact['confidence']}, "
                    f"kind={fact['kind']}, {protection}, {state})"
                )
        elif args.command == "episodes":
            for turn in store.list_episodes(
                limit=args.limit,
                include_inactive=args.all,
            ):
                state = "active" if turn.active else "forgotten"
                user = " ".join(turn.user_text.split())[:80]
                assistant = " ".join(turn.assistant_text.split())[:80]
                print(
                    f"[{turn.episode_id} | {_stamp(turn.created_at)} | "
                    f"{state} | turn={turn.id}]"
                )
                print(f"  user: {user}")
                print(f"  AI:   {assistant}")
        elif args.command == "forget-episode":
            changed = store.forget_episode(args.episode_id)
            print("forgotten" if changed else "not found or already forgotten")
        elif args.command == "restore-episode":
            changed = store.restore_episode(args.episode_id)
            print("restored" if changed else "not found or already active")
        elif args.command == "threads":
            for thread in store.list_threads(
                limit=args.limit,
                include_closed=args.all,
            ):
                print(
                    f"[{thread['status']}] {thread['thread_key']}: "
                    f"{thread['topic']} — {thread['summary']}"
                )
        elif args.command == "close-thread":
            print(
                "closed"
                if store.close_thread(args.thread_key)
                else "not found or already closed"
            )
        elif args.command == "remember":
            store.remember(
                args.key,
                args.value,
                source=args.source,
                confidence=args.confidence,
                kind=args.kind,
                actor="admin",
            )
            print(f"remembered: {args.key}={args.value}")
        elif args.command == "forget":
            print("deleted" if store.delete_fact(args.key) else "not found")
        elif args.command == "protect":
            print("protected" if store.set_fact_locked(args.key, True) else "not found")
        elif args.command == "unprotect":
            print("editable" if store.set_fact_locked(args.key, False) else "not found")
        elif args.command == "versions":
            for version in store.list_fact_versions(args.key, limit=args.limit):
                print(
                    f"[{version['id']} | {_stamp(float(version['created_at']))} | "
                    f"{version['key']} | {version['action']} | "
                    f"{version['source']}]"
                )
                print(
                    f"  before: {version['old_value']} "
                    f"(confidence={version['old_confidence']}, "
                    f"active={version['old_active']})"
                )
                print(
                    f"  after:  {version['new_value']} "
                    f"(confidence={version['new_confidence']}, "
                    f"active={version['new_active']})"
                )
                print(f"  basis:  {version['basis']}\n")
        elif args.command == "self":
            versions = store.list_self_versions(args.limit)
            if not versions:
                print("AI 还没有写下自我版本。")
            for version in versions:
                print(
                    f"[版本 {version['id']} | "
                    f"{_stamp(float(version['created_at']))} | "
                    f"{version['source']}]"
                )
                print(version["text"])
                print()
        elif args.command == "search":
            turns = store.recall(args.query, limit=args.limit)
            for turn in turns:
                print(
                    f"[{turn.episode_id} | {_stamp(turn.created_at)}] "
                    f"用户：{turn.user_text}"
                )
                print(f"AI：{turn.assistant_text}\n")
        elif args.command == "export":
            count = store.export_jsonl(args.path)
            print(f"exported={count} path={args.path}")
        elif args.command == "snapshot":
            path = Path(args.path)
            path.parent.mkdir(parents=True, exist_ok=True)
            facts = store.list_facts()
            summaries = store.list_summaries()
            stats = store.stats()
            turns = store.all_turns() if args.include_context else []
            lines = [
                "# AI 记忆库快照",
                "",
                f"- 数据库：`{cfg.memory.db_file}`",
                f"- 当前滚动工作上下文：{stats['turns']} 轮（非长期记忆）",
                f"- 长期事实：{len(facts)}",
                f"- 情节摘要：{len(summaries)}",
                "",
                "## 长期事实",
                "",
            ]
            if facts:
                for fact in facts:
                    access = "不可修改" if fact["locked"] else "可修改"
                    lines.append(
                        f"- **{fact['key']}**：{fact['value']} "
                        f"（来源：{_source_label(fact['source'])}，"
                        f"类型：{fact['kind']}，"
                        f"置信度：{fact['confidence']}，"
                        f"权限：{access}）"
                    )
            else:
                lines.append("暂无长期事实。")
            lines.extend(["", "## 情节摘要", ""])
            if summaries:
                for summary in summaries:
                    lines.extend(
                        [
                            f"### 回合 {summary.start_turn_id}～"
                            f"{summary.end_turn_id}",
                            "",
                            f"来源：AI 整理  ·  生成时间："
                            f"{_stamp(summary.created_at)}",
                            "",
                            summary.text,
                            "",
                        ]
                    )
            else:
                lines.append("暂无情节摘要。")
            if args.include_context:
                lines.extend(
                    [
                        "",
                        "## 当前滚动工作上下文",
                        "",
                        "以下仅用于保证最近对话连续，不属于长期记忆。",
                        "",
                    ]
                )
                if turns:
                    for turn in turns:
                        lines.extend(
                            [
                                f"### 回合 {turn.id}",
                                "",
                                f"经历 ID：`{turn.episode_id}`",
                                "",
                                f"时间：{_stamp(turn.created_at)}",
                                "",
                                f"**用户**：{turn.user_text}",
                                "",
                                f"**AI**：{turn.assistant_text}",
                                "",
                                "---",
                                "",
                            ]
                        )
                else:
                    lines.append("暂无工作上下文。")
            path.write_text("\n".join(lines), encoding="utf-8")
            print(f"snapshot={path}")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
