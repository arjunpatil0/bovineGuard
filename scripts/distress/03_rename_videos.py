"""
Phase 2 — Rename Raw Videos to Standardised Names
===================================================
Copies raw videos from data/raw_videos/ into data/raw_videos_renamed/
with clean, structured filenames that encode class and subtype.

Output naming convention:
    NORMAL_001.mp4
    DISTRESS_LAME_001.mp4
    DISTRESS_POST_001.mp4
    DISTRESS_TAIL_001.mp4

A rename_mapping.csv is generated for full traceability:
    original_path, new_name, new_path, class, subtype

Usage:
    # Preview what will happen (no files written)
    python scripts/distress/03_rename_videos.py --dry-run

    # Execute copy + rename
    python scripts/distress/03_rename_videos.py

    # Re-run safely (skips already-copied files)
    python scripts/distress/03_rename_videos.py
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT     = PROJECT_ROOT / "data" / "raw_videos"
DST_ROOT     = PROJECT_ROOT / "data" / "raw_videos_renamed"
MAPPING_CSV  = DST_ROOT / "rename_mapping.csv"

# Accepted video extensions
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# ── source → dest folder + prefix mapping ─────────────────────────────────────
# Each entry: (source_subpath, dest_subpath, prefix, class_label, subtype_label)
FOLDER_MAP = [
    (
        RAW_ROOT / "normal",
        DST_ROOT / "normal",
        "NORMAL",
        "normal",
        "none",
    ),
    (
        RAW_ROOT / "distress" / "lameness",
        DST_ROOT / "distress" / "lameness",
        "DISTRESS_LAME",
        "distress",
        "lameness",
    ),
    (
        RAW_ROOT / "distress" / "posture",
        DST_ROOT / "distress" / "posture",
        "DISTRESS_POST",
        "distress",
        "posture",
    ),
    (
        RAW_ROOT / "distress" / "tail",
        DST_ROOT / "distress" / "tail",
        "DISTRESS_TAIL",
        "distress",
        "tail",
    ),
]


# ── helpers ────────────────────────────────────────────────────────────────────

def collect_videos(folder: Path) -> list[Path]:
    """Return sorted list of video files in folder (non-recursive)."""
    if not folder.exists():
        return []
    files = [f for f in sorted(folder.iterdir())
             if f.is_file() and f.suffix.lower() in VIDEO_EXTS]
    return files


def build_rename_plan() -> list[dict]:
    """Build the full list of rename operations without touching any files."""
    plan = []
    for src_folder, dst_folder, prefix, cls, subtype in FOLDER_MAP:
        videos = collect_videos(src_folder)
        for idx, src in enumerate(videos, start=1):
            new_name = f"{prefix}_{idx:03d}{src.suffix.lower()}"
            dst      = dst_folder / new_name
            plan.append({
                "original_path": str(src),
                "original_name": src.name,
                "new_name":      new_name,
                "new_path":      str(dst),
                "class":         cls,
                "subtype":       subtype,
                "src":           src,
                "dst":           dst,
                "dst_folder":    dst_folder,
            })
    return plan


def print_plan(plan: list[dict]):
    """Pretty-print the rename plan grouped by class/subtype."""
    current_subtype = None
    for entry in plan:
        key = f"{entry['class']}/{entry['subtype']}"
        if key != current_subtype:
            print(f"\n  [{entry['class'].upper()} / {entry['subtype']}]")
            current_subtype = key
        already = "  (exists)" if Path(entry["new_path"]).exists() else ""
        print(f"    {entry['original_name']:<70} →  {entry['new_name']}{already}")


def write_mapping_csv(plan: list[dict]):
    """Write rename_mapping.csv into DST_ROOT."""
    with open(MAPPING_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "original_name", "original_path",
            "new_name", "new_path",
            "class", "subtype",
        ])
        writer.writeheader()
        for entry in plan:
            writer.writerow({
                "original_name": entry["original_name"],
                "original_path": entry["original_path"],
                "new_name":      entry["new_name"],
                "new_path":      entry["new_path"],
                "class":         entry["class"],
                "subtype":       entry["subtype"],
            })
    print(f"\n  [WRITE] {MAPPING_CSV}")


def execute_plan(plan: list[dict], dry_run: bool):
    """Copy (not move) videos according to plan."""
    skipped = copied = 0
    for entry in plan:
        dst: Path = entry["dst"]
        src: Path = entry["src"]

        if dst.exists():
            skipped += 1
            if dry_run:
                print(f"  [SKIP]  {entry['new_name']}  (already exists)")
            continue

        if not dry_run:
            entry["dst_folder"].mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            size_mb = src.stat().st_size / (1024 * 1024)
            print(f"  [COPY]  {entry['original_name']:<60} →  {entry['new_name']}  ({size_mb:.1f} MB)")
        else:
            size_mb = src.stat().st_size / (1024 * 1024)
            print(f"  [WILL COPY]  {entry['original_name']:<55} →  {entry['new_name']}  ({size_mb:.1f} MB)")
        copied += 1

    return copied, skipped


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Rename raw videos to standardised BOVINE_GUARD naming."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview rename plan without copying any files."
    )
    args = parser.parse_args()

    print("\n" + "=" * 65)
    mode = "DRY-RUN  (no files will be written)" if args.dry_run else "EXECUTE"
    print(f"  Phase 2 — Rename Raw Videos   [{mode}]")
    print("=" * 65)

    # Validate source exists
    if not RAW_ROOT.exists():
        print(f"[ERROR] raw_videos folder not found: {RAW_ROOT}")
        sys.exit(1)

    plan = build_rename_plan()

    if not plan:
        print("[WARN] No video files found in raw_videos/. Nothing to rename.")
        sys.exit(0)

    # Summary counts
    by_subtype: dict[str, int] = {}
    for e in plan:
        key = f"{e['class']}/{e['subtype']}"
        by_subtype[key] = by_subtype.get(key, 0) + 1

    print(f"\nFound {len(plan)} video(s) across {len(by_subtype)} folder(s):\n")
    for key, count in by_subtype.items():
        print(f"  {key:<30}  {count:>3} videos")

    print("\nRename plan:")
    print_plan(plan)

    if args.dry_run:
        print("\n" + "─" * 65)
        print("DRY-RUN complete — no files were written.")
        print("Run without --dry-run to execute the copy.\n")
        return

    # Execute
    print("\nCopying files:")
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    copied, skipped = execute_plan(plan, dry_run=False)

    # Write mapping CSV
    write_mapping_csv(plan)

    print(f"\n{'─' * 65}")
    print(f"[DONE]  Copied: {copied}   Skipped (already existed): {skipped}")
    print(f"        Destination → {DST_ROOT}")
    print(f"        Mapping CSV → {MAPPING_CSV}")
    print("\nNext step: run  python scripts/distress/04_split_videos.py\n")


if __name__ == "__main__":
    main()
