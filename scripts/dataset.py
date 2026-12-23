"""Read, unpack and validate the released ViRAT JSONL splits (standard library only)."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "classification": "Anomaly_Detection_and_Understanding",
    "timestamp": "Anomaly_Detection_and_Understanding",
    "cause": "Temporal_reasoning", "main_action": "Temporal_reasoning",
    "immediate_result": "Temporal_reasoning", "long_term_implication": "Temporal_reasoning",
    "atomic_actions": "Part_whole", "micro_interactions": "Part_whole",
    "composite_action": "Part_whole",
}


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: blank JSONL record")
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc


def inspect_split(path):
    ids, videos, tasks, groups = set(), defaultdict(Counter), Counter(), Counter()
    empty_references = Counter()
    for line_no, record in enumerate(read_jsonl(path), 1):
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        for key in ["id", "video", "type", "task", "conversations"]:
            if key not in record:
                raise ValueError(f"{path}:{line_no}: missing {key}")
        rid, video, task = record["id"], record["video"], record["task"]
        if not isinstance(rid, int) or isinstance(rid, bool) or rid in ids:
            raise ValueError(f"{path}:{line_no}: invalid or repeated id")
        if not isinstance(video, str) or not video:
            raise ValueError(f"{path}:{line_no}: missing video filename")
        if task not in TASKS or record["type"] != TASKS[task]:
            raise ValueError(f"{path}:{line_no}: unknown task or inconsistent task group")
        conv = record["conversations"]
        if not isinstance(conv, list) or len(conv) != 2:
            raise ValueError(f"{path}:{line_no}: expected one question/answer pair")
        for turn, role in zip(conv, ["human", "gpt"]):
            if not isinstance(turn, dict) or turn.get("from") != role:
                raise ValueError(f"{path}:{line_no}: unexpected conversation role")
            if not isinstance(turn.get("value"), str):
                raise ValueError(f"{path}:{line_no}: conversation value must be a string")
            if role == "human" and not turn["value"].strip():
                raise ValueError(f"{path}:{line_no}: empty question")
        if not conv[1]["value"].strip():
            empty_references[task] += 1
        ids.add(rid)
        videos[video][task] += 1
        tasks[task] += 1
        groups[record["type"]] += 1
    if not ids:
        raise ValueError(f"{path}: empty split")
    for video, counts in videos.items():
        if counts != Counter({task: 1 for task in TASKS}):
            raise ValueError(f"{path}: {video} does not have exactly one record per task")
    summary = {"qa_pairs": len(ids), "videos": len(videos), "tasks": dict(tasks), "groups": dict(groups),
               "empty_reference_answers": sum(empty_references.values()),
               "empty_reference_tasks": dict(empty_references)}
    return summary, set(videos)


def verify_archives(manifest):
    for spec in manifest["splits"].values():
        digest = hashlib.sha256()
        count = 0
        with gzip.open(ROOT / "data" / spec["archive"], "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                count += len(block)
        if digest.hexdigest() != spec["uncompressed_sha256"] or count != spec["uncompressed_bytes"]:
            raise ValueError(f"Archive checksum mismatch: {spec['archive']}")


def unpack(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    verify_archives(manifest)
    targets = [(ROOT / "data" / s["archive"], output_dir / s["original_filename"])
               for s in manifest["splits"].values()]
    for _, dest in targets:
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite {dest}")
    for archive, dest in targets:
        with gzip.open(archive, "rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stats = sub.add_parser("stats", help="Inspect both splits without unpacking")
    check = sub.add_parser("validate", help="Validate schema, task coverage, split isolation and checksums")
    for item in [stats, check]:
        item.add_argument("--train", type=Path, default=ROOT / "data/train.jsonl.gz")
        item.add_argument("--test", type=Path, default=ROOT / "data/test.jsonl.gz")
    check.add_argument("--strict", action="store_true", help="Also fail on empty reference answers")
    extract = sub.add_parser("unpack", help="Recover the exact original JSONL files")
    extract.add_argument("--output-dir", type=Path, default=ROOT / "data/unpacked")
    args = parser.parse_args()
    if args.command == "unpack":
        unpack(args.output_dir)
        return
    result, video_sets = {}, []
    for name, path in [("train", args.train), ("test", args.test)]:
        result[name], videos = inspect_split(path)
        video_sets.append(videos)
    overlap = video_sets[0] & video_sets[1]
    if overlap:
        raise ValueError(f"Train/test video overlap: {len(overlap)}")
    result["train_test_video_overlap"] = 0
    result["total_qa_pairs"] = sum(result[n]["qa_pairs"] for n in ["train", "test"])
    result["total_videos"] = len(video_sets[0] | video_sets[1])
    if args.command == "validate":
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        for name in ["train", "test"]:
            spec = manifest["splits"][name]
            for key in ["qa_pairs", "videos"]:
                if result[name][key] != spec[key]:
                    raise ValueError(f"Unexpected {name} {key}")
        verify_archives(manifest)
        result["archive_checksums_verified"] = True
    result["empty_reference_answers"] = sum(result[n]["empty_reference_answers"] for n in ["train", "test"])
    if result["empty_reference_answers"]:
        result["data_quality_note"] = "Empty source reference answers are preserved; see data/quality_report.json"
    print(json.dumps(result, indent=2))
    if args.command == "validate" and args.strict and result["empty_reference_answers"]:
        raise SystemExit("Strict validation: empty reference answers found; no dataset records were changed")


if __name__ == "__main__":
    main()
