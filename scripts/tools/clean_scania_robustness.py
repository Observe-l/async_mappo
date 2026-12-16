#!/usr/bin/env python3
"""Remove per-truck debug folders from successfully completed Scania seeds."""

import argparse
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2] / "results/scania_robustness_800ep"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Show the cleanup totals without deleting")
    args = parser.parse_args()
    if not ROOT.is_dir():
        parser.error(f"Results directory not found: {ROOT}")
    root = ROOT.resolve()
    seeds = folders = total_bytes = 0
    for marker in sorted(root.glob("*/*/*/network_seed_*/exit_code")):
        if marker.resolve() != marker or marker.read_text().strip() != "0":
            continue
        seed = marker.parent
        removed = size = 0
        for debug in seed.glob("async_mappo/*/*/debug"):
            if not debug.parent.name.isdecimal() or not debug.is_dir() or debug.resolve() != debug:
                continue
            size += sum(file.stat().st_size for file in debug.rglob("*")
                        if not file.is_symlink() and file.is_file())
            if not args.dry_run:
                shutil.rmtree(debug)
            removed += 1
        if removed:
            seeds += 1
            folders += removed
            total_bytes += size
            print(f"{seed.relative_to(root)}: {removed} debug folders, {size / 2**20:.1f} MiB")
    action = "Would remove" if args.dry_run else "Removed"
    print(f"{action} {folders} debug folders across {seeds} seeds ({total_bytes / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
