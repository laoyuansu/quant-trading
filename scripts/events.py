"""Collect official event documents and analyze with the signed-in Codex CLI."""
import argparse
import json
from pathlib import Path

from quant_stock.events import analyze, import_analysis, import_text, import_url, rebuild


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("import-url")
    fetch.add_argument("url")
    fetch.add_argument("--title")
    fetch.add_argument("--published-at")
    local = commands.add_parser("import-file")
    local.add_argument("path", type=Path)
    local.add_argument("--source-url", required=True)
    local.add_argument("--title", required=True)
    local.add_argument("--published-at")
    ai = commands.add_parser("analyze")
    ai.add_argument("--limit", type=int, default=3)
    ai.add_argument("--event-id")
    ai.add_argument("--timeout", type=int, default=150)
    imported = commands.add_parser("import-analysis", help="Import JSON authored in a Codex app task; record declared provenance")
    imported.add_argument("path", type=Path)
    imported.add_argument("--model-id", required=True)
    commands.add_parser("status")
    args = parser.parse_args()
    if args.command == "import-url":
        result = import_url(args.url, title=args.title, published_at=args.published_at)
    elif args.command == "import-file":
        result = import_text(args.path.read_text(encoding="utf-8"), title=args.title,
                             source_url=args.source_url, published_at=args.published_at)
    elif args.command == "analyze":
        result = analyze(limit=args.limit, event_id=args.event_id, timeout=args.timeout)
    elif args.command == "import-analysis":
        result = import_analysis(json.loads(args.path.read_text(encoding="utf-8")), model_id=args.model_id)
    else:
        result = rebuild()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == "analyze" and (result.get("last_run") or {}).get("status") not in ("analyzed", None):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
