"""Run an initial video-QA inference example with uniform or HMRS sampling."""
import argparse
import base64
import csv
import io
from itertools import islice
from pathlib import Path

from dataset import ROOT, read_jsonl


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return number


def build_messages(question, images):
    content = []
    for image in images:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}})
    content.append({"type": "text", "text": question.replace("<video>", "").strip()})
    return [{"role": "user", "content": content}]


def index_videos(roots):
    result = {}
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    for root in roots:
        root = root.resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                if path.name in result and result[path.name] != path:
                    raise ValueError(f"Ambiguous filename {path.name}; provide video roots with unique filenames")
                result[path.name] = path
    return result


def uniform_images(path, count):
    import cv2
    import numpy as np
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 1:
            raise ValueError(f"No frames reported for {path}")
        images = []
        for index in np.linspace(0, total - 1, min(count, total), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index} in {path}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((448, 448))
            images.append(image)
        return images
    finally:
        cap.release()


def hmrs_images(sampler, path):
    from PIL import Image
    frames, indices = sampler.extract_frames(str(path))
    scores = sampler.compute_contrastive_scores(frames)
    sampled, _ = sampler.assign_tiers(frames, indices, scores)
    packed = sampler.pack_grids(sampled)
    return [Image.fromarray(tile) for tier in ["high_res", "mid_res", "low_res"] for tile in packed[tier]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Compatible HF model ID or a local model checkpoint")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/test.jsonl.gz")
    parser.add_argument("--video-root", type=Path, action="append", required=True,
                        help="Search recursively for video filenames; repeat for multiple roots")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/predictions.csv")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=positive, help="Optional number of QA records")
    parser.add_argument("--sampling", choices=["uniform", "hmrs"], default="uniform")
    parser.add_argument("--num-frames", type=positive, default=8, help="Uniform mode only")
    parser.add_argument("--high-res-blocks", type=int, default=3)
    parser.add_argument("--mid-res-blocks", type=int, default=4)
    parser.add_argument("--low-res-blocks", type=int, default=3)
    parser.add_argument("--pre-sample-interval", type=positive, default=16)
    parser.add_argument("--max-new-tokens", type=positive, default=512)
    parser.add_argument("--max-model-len", type=positive, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--tensor-parallel-size", type=positive, default=1)
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists: {args.output}; use a new path or --overwrite")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization must be between 0 and 1")
    if min(args.high_res_blocks, args.mid_res_blocks, args.low_res_blocks) < 0:
        parser.error("HMRS block counts must be nonnegative")
    if args.high_res_blocks + args.mid_res_blocks + args.low_res_blocks < 1:
        parser.error("Choose at least one HMRS block")
    records = list(islice(read_jsonl(args.dataset), args.limit))
    if not records:
        parser.error("Dataset has no records")
    videos = index_videos(args.video_root)
    missing = sorted({r["video"] for r in records} - videos.keys())
    if missing:
        parser.error(f"Missing {len(missing)} videos, including {missing[:3]}; provide their source-video roots")
    sampler = None
    if args.sampling == "hmrs":
        from hmrs import HierarchicalFrameSampler
        sampler = HierarchicalFrameSampler(
            high_res_blocks=args.high_res_blocks, mid_res_blocks=args.mid_res_blocks,
            low_res_blocks=args.low_res_blocks, pre_sample_interval=args.pre_sample_interval)
        sampler.load_dictionaries(str(ROOT / "prompts/anomaly_actions.txt"), str(ROOT / "prompts/normal_actions.txt"))
    from model_backend import VLLMEngine
    engine = VLLMEngine(args.model, max_model_len=args.max_model_len,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        tensor_parallel_size=args.tensor_parallel_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with args.output.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_name", "id", "type", "task", "prompt", "ground_truth", "prediction"])
        writer.writeheader()
        cached_video, images = None, None
        for index, record in enumerate(records, 1):
            video = record["video"]
            if video != cached_video:
                images = hmrs_images(sampler, videos[video]) if sampler else uniform_images(videos[video], args.num_frames)
                cached_video = video
            conv = record["conversations"]
            prompt = conv[0]["value"]
            prediction = engine.generate(build_messages(prompt, images), max_new_tokens=args.max_new_tokens)
            writer.writerow({"video_name": video, "id": record["id"], "type": record["type"], "task": record["task"],
                             "prompt": prompt, "ground_truth": conv[1]["value"], "prediction": prediction})
            stream.flush()
            print(f"[{index}/{len(records)}] {video} / {record['task']}")
    print(args.output)


if __name__ == "__main__":
    main()
