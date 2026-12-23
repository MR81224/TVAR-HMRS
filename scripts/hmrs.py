"""
Hierarchical Multi-Resolution Frame Sampler (HMRS)
====================================================
Rank-based HMRS utility adapted from the supplied project implementation.
This source uses the contrastive mean anomaly/normal dictionary scoring variant.

Pipeline:
  1. Dense pre-sampling  – extract one frame every `pre_sample_interval` frames
  2. Contrastive scoring – rank frames by:
         score = sim_anom / (sim_anom + sim_norm)
     where sim_anom = mean cosine similarity to CCTV-framed anomaly prompts
           sim_norm = mean cosine similarity to CCTV-framed normal prompts
  3. Hierarchical assignment – top-K frames → high-res,
                               next-M frames → mid-res,
                               next-N frames → low-res
  4. Grid packing  – mid-res frames packed into 2×2 tiles,
                     low-res frames packed into 4×4 tiles
                     (matching InternVL2 visual token consumption)

Resolution scheme (base = 448):
  high : 448×448  → 256 visual tokens each
  mid  : 224×224  → 64  visual tokens each  (4 per tile = 256 tokens/tile)
  low  : 112×112  → 16  visual tokens each  (16 per tile = 256 tokens/tile)

All three tiers therefore consume the same number of visual tokens per block,
making token budget accounting straightforward.

Usage
-----
  python scripts/hmrs.py \\
      --video        path/to/video.mp4 \\
      --anomaly_dict prompts/anomaly_actions.txt \\
      --normal_dict  prompts/normal_actions.txt \\
      --output_dir   ./output \\
      --high_res_blocks 3 \\
      --mid_res_blocks  4 \\
      --low_res_blocks  3 \\
      --pre_sample_interval 16 \\
      --token_budget 2560
"""

import os
import argparse
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import open_clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------------------------------------------------------
# CCTV framing templates  (same as validated in dict_quality_eval_v2.py)
# ---------------------------------------------------------------------------
FRAMING_TEMPLATES = [
    "CCTV footage showing {prompt}",
    "surveillance camera recording of {prompt}",
    "security camera view of {prompt}",
]


def apply_framing(prompts: list) -> list:
    """Expand M prompts → M*T framed prompts (T = number of templates)."""
    return [t.format(prompt=p) for p in prompts for t in FRAMING_TEMPLATES]


# ---------------------------------------------------------------------------
# Token budget helpers
# ---------------------------------------------------------------------------

def tokens_per_frame(resolution: int, patch_size: int = 14, downsample_ratio: float = 0.5) -> int:
    """
    Number of visual tokens a single frame produces in InternVL2.
    Default patch size is 14 (ViT-14 backbone used in InternVL2).
    """
    # InternVL2 spatially downsamples the patch grid by 0.5 on each axis.
    n_patches = int((resolution // patch_size) * downsample_ratio)
    return n_patches * n_patches


def frames_per_tier_from_budget(
    token_budget: int,
    high_res: int,
    mid_res: int,
    low_res: int,
    high_blocks: int,
    mid_blocks: int,
    low_blocks: int,
    frames_per_mid_tile: int = 4,
    frames_per_low_tile: int = 16,
) -> dict:
    """
    Given a token budget, compute how many tokens each tier consumes
    and report whether the configuration fits.
    """
    tok_high = tokens_per_frame(high_res) * high_blocks
    tok_mid  = tokens_per_frame(mid_res)  * frames_per_mid_tile * mid_blocks   # per tile (not per frame)
    tok_low  = tokens_per_frame(low_res)  * frames_per_low_tile * low_blocks   # per tile

    # Each mid tile packs frames_per_mid_tile frames; same token cost as one high-res frame
    # Each low tile packs frames_per_low_tile frames; same token cost as one high-res frame
    total_tokens = tok_high + tok_mid + tok_low
    return {
        "tokens_high": tok_high,
        "tokens_mid":  tok_mid,
        "tokens_low":  tok_low,
        "total_tokens": total_tokens,
        "fits_budget": total_tokens <= token_budget,
    }


# ---------------------------------------------------------------------------
# Main sampler class
# ---------------------------------------------------------------------------

class HierarchicalFrameSampler:
    """
    Hierarchical Multi-Resolution Frame Sampler with contrastive CLIP scoring.

    Args:
        high_res_blocks : number of high-resolution blocks (1 frame each)
        mid_res_blocks  : number of mid-resolution blocks  (4 frames per 2×2 tile)
        low_res_blocks  : number of low-resolution blocks  (16 frames per 4×4 tile)
        base_resolution : spatial resolution of high-res frames (default 448)
        pre_sample_interval : dense pre-sampling interval in frames (default 16)
        token_budget    : informational only — printed at init for verification
        clip_model_name : open_clip model name (default ViT-B-32)
        clip_pretrained : open_clip pretrained weights tag (default openai)
    """

    def __init__(
        self,
        high_res_blocks: int = 3,
        mid_res_blocks: int  = 4,
        low_res_blocks: int  = 3,
        base_resolution: int = 448,
        pre_sample_interval: int = 16,
        token_budget: Optional[int] = None,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "openai",
    ):
        if min(high_res_blocks, mid_res_blocks, low_res_blocks) < 0 or high_res_blocks + mid_res_blocks + low_res_blocks == 0:
            raise ValueError("Choose nonnegative block counts with at least one block")
        if pre_sample_interval < 1 or base_resolution < 112 or base_resolution % 112:
            raise ValueError("Interval must be positive; base resolution must be a positive multiple of 112")
        self.high_res_blocks = high_res_blocks
        self.mid_res_blocks  = mid_res_blocks
        self.low_res_blocks  = low_res_blocks
        self.base_resolution = base_resolution
        self.pre_sample_interval = pre_sample_interval

        # Derived resolutions
        self.high_res = base_resolution          # 448
        self.mid_res  = base_resolution // 2     # 224
        self.low_res  = base_resolution // 4     # 112

        # Frame counts per tier
        self.n_high = high_res_blocks            # 1 frame per block
        self.n_mid  = mid_res_blocks * 4         # 4 frames per 2×2 tile
        self.n_low  = low_res_blocks * 16        # 16 frames per 4×4 tile
        self.total_frames_needed = self.n_high + self.n_mid + self.n_low

        # Token budget reporting
        if token_budget is not None:
            budget_info = frames_per_tier_from_budget(
                token_budget,
                self.high_res, self.mid_res, self.low_res,
                high_res_blocks, mid_res_blocks, low_res_blocks,
            )
            print(f"[HMRS] Token budget check:")
            print(f"       High-res tokens : {budget_info['tokens_high']}")
            print(f"       Mid-res  tokens : {budget_info['tokens_mid']}")
            print(f"       Low-res  tokens : {budget_info['tokens_low']}")
            print(f"       Total           : {budget_info['total_tokens']} / {token_budget} "
                  f"({'OK' if budget_info['fits_budget'] else 'EXCEEDS BUDGET'})")

        print(f"[HMRS] Frame allocation: "
              f"{self.n_high} high + {self.n_mid} mid + {self.n_low} low "
              f"= {self.total_frames_needed} total frames")
        print(f"[HMRS] Pre-sample interval: every {pre_sample_interval} frames")

        # Load open_clip model
        print(f"[HMRS] Loading open_clip {clip_model_name} ({clip_pretrained})...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model_name, pretrained=clip_pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(clip_model_name)
        self.clip_model = self.clip_model.to(self.device).eval()
        print(f"[HMRS] CLIP loaded on {self.device}")

        # Dictionary embeddings — populated by load_dictionaries()
        self.anom_embs = None
        self.norm_embs = None

    # ------------------------------------------------------------------
    # Dictionary loading
    # ------------------------------------------------------------------

    def load_dictionaries(
        self,
        anomaly_dict_file: str,
        normal_dict_file: str,
        use_framing: bool = True,
    ):
        """
        Load and encode both dictionaries with optional CCTV framing.

        Args:
            anomaly_dict_file : path to anomaly prompts (.txt, one per line)
            normal_dict_file  : path to normal prompts  (.txt, one per line)
            use_framing       : apply CCTV-style template framing (recommended)
        """
        anom_raw = self._read_prompt_file(anomaly_dict_file)
        norm_raw = self._read_prompt_file(normal_dict_file)
        if not anom_raw or not norm_raw:
            raise ValueError("Both prompt dictionaries must contain nonempty lines")

        if use_framing:
            anom_prompts = apply_framing(anom_raw)
            norm_prompts = apply_framing(norm_raw)
            print(f"[HMRS] Framing applied: "
                  f"{len(anom_raw)} → {len(anom_prompts)} anomaly prompts, "
                  f"{len(norm_raw)} → {len(norm_prompts)} normal prompts")
        else:
            anom_prompts = anom_raw
            norm_prompts = norm_raw
            print(f"[HMRS] No framing: "
                  f"{len(anom_prompts)} anomaly, {len(norm_prompts)} normal prompts")

        print("[HMRS] Encoding anomaly dictionary...")
        self.anom_embs = self._encode_texts(anom_prompts)   # (Ma, D)
        print("[HMRS] Encoding normal dictionary...")
        self.norm_embs = self._encode_texts(norm_prompts)   # (Mn, D)
        print("[HMRS] Dictionaries ready.")

    @staticmethod
    def _read_prompt_file(path: str) -> list:
        with open(path, "r", encoding="utf-8") as f:
            return [l.strip() for l in f if l.strip()]

    @torch.no_grad()
    def _encode_texts(self, texts: list, batch_size: int = 64) -> torch.Tensor:
        """Encode a list of strings into L2-normalised CLIP text embeddings."""
        all_embs = []
        for i in range(0, len(texts), batch_size):
            tokens = self.tokenizer(texts[i: i + batch_size]).to(self.device)
            embs   = self.clip_model.encode_text(tokens)
            embs   = F.normalize(embs, dim=-1)
            all_embs.append(embs.cpu())
        return torch.cat(all_embs, dim=0)

    # ------------------------------------------------------------------
    # Frame extraction (dense pre-sampling)
    # ------------------------------------------------------------------

    def extract_frames(self, video_path: str) -> tuple:
        """
        Densely extract one frame every `pre_sample_interval` frames.

        Returns:
            frames       : list of np.ndarray (H, W, 3) in RGB
            frame_indices: list of int (original frame numbers in the video)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS)
        print(f"[HMRS] Video: {os.path.basename(video_path)} | "
              f"{total} frames | {fps:.1f} fps")

        frames, indices = [], []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % self.pre_sample_interval == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                indices.append(idx)
            idx += 1
        cap.release()

        print(f"[HMRS] Pre-sampled {len(frames)} frames "
              f"(interval={self.pre_sample_interval})")

        if not frames:
            raise ValueError(f"No decodable frames in {video_path}")
        if len(frames) < self.total_frames_needed:
            print(f"[WARN] Only {len(frames)} frames available but "
                  f"{self.total_frames_needed} needed. "
                  f"Reduce pre_sample_interval or block counts.")

        return frames, indices

    # ------------------------------------------------------------------
    # Contrastive scoring
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_contrastive_scores(
        self,
        frames: list,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Compute per-frame contrastive anomaly relevance score:

            score_i = sim_anom_i / (sim_anom_i + sim_norm_i)

        where sim_anom_i = mean cosine similarity of frame i to anomaly dict
              sim_norm_i = mean cosine similarity of frame i to normal dict

        Returns: np.ndarray of shape (F,), raw contrastive ratios (not calibrated probabilities)
        """
        if self.anom_embs is None or self.norm_embs is None:
            raise RuntimeError(
                "Dictionaries not loaded. Call load_dictionaries() first.")

        scores = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i: i + batch_size]

            # Preprocess frames → CLIP input tensors
            tensors = torch.stack([
                self.preprocess(Image.fromarray(f)) for f in batch
            ]).to(self.device)

            # Encode visual features
            vis_embs = self.clip_model.encode_image(tensors)
            vis_embs = F.normalize(vis_embs, dim=-1).cpu()  # (B, D)

            # Mean similarity to each dictionary
            sim_anom = (vis_embs @ self.anom_embs.T).mean(dim=1)  # (B,)
            sim_norm = (vis_embs @ self.norm_embs.T).mean(dim=1)  # (B,)

            # Original contrastive ratio; cosine values do not imply a calibrated probability
            denom = (sim_anom + sim_norm).clamp(min=1e-8)
            batch_scores = (sim_anom / denom).numpy()
            scores.extend(batch_scores.tolist())

            processed = min(i + batch_size, len(frames))
            if processed % (batch_size * 10) == 0 or processed == len(frames):
                print(f"[HMRS] Scored {processed}/{len(frames)} frames")

        return np.array(scores)

    # ------------------------------------------------------------------
    # Hierarchical frame assignment
    # ------------------------------------------------------------------

    def assign_tiers(
        self,
        frames: list,
        frame_indices: list,
        scores: np.ndarray,
    ) -> dict:
        """
        Rank frames by contrastive score and assign to resolution tiers.

        Rank-based assignment rule:
          - Top n_high frames          → high resolution (448×448)
          - Next n_mid frames          → mid  resolution (224×224), packed 2×2
          - Next n_low frames          → low  resolution (112×112), packed 4×4

        Within each tier, frames are re-sorted by their original temporal
        order so that grid packing is temporally coherent.
        """
        n = len(frames)
        use = min(n, self.total_frames_needed)

        # ── Per-video min-max normalization ──────────────────────────────────
        raw_min   = float(scores.min())
        raw_max   = float(scores.max())
        raw_range = raw_max - raw_min

        if raw_range > 1e-6:
            scores_norm = (scores - raw_min) / raw_range
            print(f"[HMRS] Score normalization: "
                  f"raw [{raw_min:.6f}, {raw_max:.6f}] "
                  f"-> normalized [0.000, 1.000]")
        else:
            scores_norm = scores.copy()
            print("[HMRS] WARNING: Score range is flat. "
                  "Ties retain the supplied rank-order selection behavior.")

        # Global rank by normalized score (descending)
        ranked = np.argsort(scores_norm)[::-1][:use]

        # Slice into tiers
        high_idx = ranked[:self.n_high]
        mid_idx  = ranked[self.n_high: self.n_high + self.n_mid]
        low_idx  = ranked[self.n_high + self.n_mid: use]

        # Re-sort within each tier by temporal order
        high_idx = np.sort(high_idx)
        mid_idx  = np.sort(mid_idx)
        low_idx  = np.sort(low_idx)

        def collect(idx_array):
            return {
                "frames":      [frames[i]            for i in idx_array],
                "indices":     [frame_indices[i]      for i in idx_array],
                "scores":      [float(scores_norm[i]) for i in idx_array],
                "scores_raw":  [float(scores[i])      for i in idx_array],
            }

        sampled = {
            "high_res": {**collect(high_idx), "resolution": self.high_res},
            "mid_res":  {**collect(mid_idx),  "resolution": self.mid_res},
            "low_res":  {**collect(low_idx),  "resolution": self.low_res},
        }

        self._print_tier_summary(sampled)
        return sampled, scores_norm

    def _print_tier_summary(self, sampled: dict):
        print("\n" + "=" * 70)
        print("  HMRS TIER ASSIGNMENT SUMMARY")
        print("=" * 70)
        for tier, label in [("high_res", "HIGH"), ("mid_res", "MID"), ("low_res", "LOW")]:
            d   = sampled[tier]
            res = d["resolution"]
            n   = len(d["frames"])
            s   = d["scores"]        # normalized [0,1]
            sr  = d["scores_raw"]    # raw contrastive values
            print(f"  {label:4s}  {res}\u00d7{res}  |  {n:3d} frames  |  "
                  f"norm [{min(s):.3f}, {max(s):.3f}]  "
                  f"raw [{min(sr):.5f}, {max(sr):.5f}]")
            print(f"        frame indices: {d['indices']}")
        print(f"\n  Total frames fed to MLLM: {self.total_frames_needed}")
        print("=" * 70 + "\n")


    # ------------------------------------------------------------------
    # Grid packing
    # ------------------------------------------------------------------

    def pack_grids(self, sampled: dict) -> dict:
        """
        Pack mid-res and low-res frames into tiles that each occupy
        the same canvas size as one high-res frame (base_resolution²).

        Returns a dict with packed numpy arrays ready for inspection
        or feeding into a visual encoder.

        high_res : list of (base_res, base_res, 3)  — one per block
        mid_res  : list of (base_res, base_res, 3)  — 2×2 packed tiles
        low_res  : list of (base_res, base_res, 3)  — 4×4 packed tiles
        """
        packed = {}

        # High-res: resize each frame to base_resolution
        packed["high_res"] = [
            cv2.resize(f, (self.high_res, self.high_res))
            for f in sampled["high_res"]["frames"]
        ]

        # Mid-res: pack 4 frames into 2×2 tiles at mid_res each
        packed["mid_res"] = []
        for b in range(self.mid_res_blocks):
            tile = np.zeros((self.base_resolution, self.base_resolution, 3),
                            dtype=np.uint8)
            for g in range(4):
                fi = b * 4 + g
                if fi >= len(sampled["mid_res"]["frames"]):
                    break
                f_small = cv2.resize(sampled["mid_res"]["frames"][fi],
                                     (self.mid_res, self.mid_res))
                r, c = divmod(g, 2)
                tile[r*self.mid_res:(r+1)*self.mid_res,
                     c*self.mid_res:(c+1)*self.mid_res] = f_small
            packed["mid_res"].append(tile)

        # Low-res: pack 16 frames into 4×4 tiles at low_res each
        packed["low_res"] = []
        for b in range(self.low_res_blocks):
            tile = np.zeros((self.base_resolution, self.base_resolution, 3),
                            dtype=np.uint8)
            for g in range(16):
                fi = b * 16 + g
                if fi >= len(sampled["low_res"]["frames"]):
                    break
                f_small = cv2.resize(sampled["low_res"]["frames"][fi],
                                     (self.low_res, self.low_res))
                r, c = divmod(g, 4)
                tile[r*self.low_res:(r+1)*self.low_res,
                     c*self.low_res:(c+1)*self.low_res] = f_small
            packed["low_res"].append(tile)

        return packed

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def create_visualization(
        self,
        sampled: dict,
        output_path: str,
        video_name: str = "",
    ):
        """
        Create a figure showing all sampled frames arranged by resolution tier.

        Layout: one subplot per block.
          - Green border  = high-resolution block
          - Blue border   = mid-resolution block  (2×2 grid shown)
          - Red border    = low-resolution block  (4×4 grid shown)
        """
        total_blocks = self.high_res_blocks + self.mid_res_blocks + self.low_res_blocks
        cols = min(8, total_blocks)
        rows = (total_blocks + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols,
                                  figsize=(cols * 3, rows * 3.8))
        fig.suptitle(
            f"HMRS — Hierarchical Multi-Resolution Frame Sampling\n{video_name}",
            fontsize=13, fontweight="bold"
        )

        axes_flat = np.array(axes).flatten() if rows > 1 else np.array(axes).reshape(-1)
        block_idx = 0

        # ── High-resolution blocks ──────────────────────────────────────────
        for i in range(self.high_res_blocks):
            ax = axes_flat[block_idx]
            if i < len(sampled["high_res"]["frames"]):
                frame  = cv2.resize(sampled["high_res"]["frames"][i],
                                    (self.high_res, self.high_res))
                fnum   = sampled["high_res"]["indices"][i]
                fscore = sampled["high_res"]["scores"][i]
                ax.imshow(frame)
                ax.set_title(
                    f"HIGH  {self.high_res}px\nFrame {fnum}\nScore {fscore:.3f}",
                    fontsize=7.5, fontweight="bold", color="#1B5E20"
                )
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_edgecolor("#4CAF50")
                spine.set_linewidth(3)
                spine.set_visible(True)
            block_idx += 1

        # ── Mid-resolution blocks (2×2 grid) ────────────────────────────────
        for b in range(self.mid_res_blocks):
            ax = axes_flat[block_idx]
            tile = np.zeros((self.base_resolution, self.base_resolution, 3),
                            dtype=np.uint8)
            frame_labels = []
            scores_in_tile = []
            for g in range(4):
                fi = b * 4 + g
                if fi < len(sampled["mid_res"]["frames"]):
                    f_small = cv2.resize(sampled["mid_res"]["frames"][fi],
                                         (self.mid_res, self.mid_res))
                    r, c = divmod(g, 2)
                    tile[r*self.mid_res:(r+1)*self.mid_res,
                         c*self.mid_res:(c+1)*self.mid_res] = f_small
                    frame_labels.append(sampled["mid_res"]["indices"][fi])
                    scores_in_tile.append(sampled["mid_res"]["scores"][fi])

            ax.imshow(tile)
            avg_score = float(np.mean(scores_in_tile)) if scores_in_tile else 0.0
            ax.set_title(
                f"MID  {self.mid_res}px  (2×2)\n"
                f"Frames {frame_labels}\nAvg score {avg_score:.3f}",
                fontsize=7, fontweight="bold", color="#0D47A1"
            )
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2196F3")
                spine.set_linewidth(3)
                spine.set_visible(True)
            block_idx += 1

        # ── Low-resolution blocks (4×4 grid) ────────────────────────────────
        for b in range(self.low_res_blocks):
            ax = axes_flat[block_idx]
            tile = np.zeros((self.base_resolution, self.base_resolution, 3),
                            dtype=np.uint8)
            scores_in_tile = []
            first_frame, last_frame = None, None
            for g in range(16):
                fi = b * 16 + g
                if fi < len(sampled["low_res"]["frames"]):
                    f_small = cv2.resize(sampled["low_res"]["frames"][fi],
                                         (self.low_res, self.low_res))
                    r, c = divmod(g, 4)
                    tile[r*self.low_res:(r+1)*self.low_res,
                         c*self.low_res:(c+1)*self.low_res] = f_small
                    scores_in_tile.append(sampled["low_res"]["scores"][fi])
                    if first_frame is None:
                        first_frame = sampled["low_res"]["indices"][fi]
                    last_frame = sampled["low_res"]["indices"][fi]

            ax.imshow(tile)
            avg_score = float(np.mean(scores_in_tile)) if scores_in_tile else 0.0
            ax.set_title(
                f"LOW  {self.low_res}px  (4×4)\n"
                f"Frames {first_frame}–{last_frame}\nAvg score {avg_score:.3f}",
                fontsize=7, fontweight="bold", color="#B71C1C"
            )
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_edgecolor("#F44336")
                spine.set_linewidth(3)
                spine.set_visible(True)
            block_idx += 1

        # Hide unused subplots
        for ax in axes_flat[block_idx:]:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[HMRS] Visualization saved → {output_path}")

    def create_score_timeline(
        self,
        frame_indices: list,
        scores_norm: np.ndarray,
        scores_raw: np.ndarray,
        sampled: dict,
        output_path: str,
        video_name: str = "",
    ):
        """
        Plot normalized contrastive scores over time with tier assignments
        colour-coded. A secondary y-axis shows the raw contrastive values
        for reference.
        """
        high_set = set(sampled["high_res"]["indices"])
        mid_set  = set(sampled["mid_res"]["indices"])
        low_set  = set(sampled["low_res"]["indices"])

        colors = []
        for fi in frame_indices:
            if fi in high_set:
                colors.append("#4CAF50")
            elif fi in mid_set:
                colors.append("#2196F3")
            elif fi in low_set:
                colors.append("#F44336")
            else:
                colors.append("#BDBDBD")

        fig, ax1 = plt.subplots(figsize=(14, 4))

        # Primary axis — normalized scores [0, 1]
        ax1.plot(frame_indices, scores_norm, color="#90A4AE",
                 linewidth=1, alpha=0.6, zorder=1)
        ax1.scatter(frame_indices, scores_norm, c=colors, s=18, zorder=2)
        ax1.set_ylim(-0.05, 1.05)
        ax1.set_ylabel("Normalized anomaly score  [0, 1]", fontsize=10)
        ax1.set_xlabel("Frame index", fontsize=11)

        # Secondary axis — raw contrastive values (for reference)
        ax2 = ax1.twinx()
        raw_min = float(scores_raw.min())
        raw_max = float(scores_raw.max())
        ax2.set_ylim(raw_min - (raw_max - raw_min) * 0.05,
                     raw_max + (raw_max - raw_min) * 0.05)
        ax2.set_ylabel(f"Raw contrastive score  [{raw_min:.5f}, {raw_max:.5f}]",
                       fontsize=9, color="#607D8B")
        ax2.tick_params(axis="y", labelcolor="#607D8B", labelsize=8)

        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#4CAF50", markersize=9,
                   label=f"High-res  ({self.n_high} frames)"),
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#2196F3", markersize=9,
                   label=f"Mid-res   ({self.n_mid} frames)"),
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#F44336", markersize=9,
                   label=f"Low-res   ({self.n_low} frames)"),
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#BDBDBD", markersize=9,
                   label="Not sampled"),
        ]
        ax1.legend(handles=legend_elements, fontsize=9, loc="upper left")
        ax1.set_title(
            f"HMRS Score Timeline  {video_name}  "
            f"(left=normalized, right=raw contrastive)",
            fontsize=11
        )
        ax1.grid(True, alpha=0.25)
        fig.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[HMRS] Timeline saved → {output_path}")


    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        anomaly_dict_file: str,
        normal_dict_file: str,
        output_dir: str = "output",
        use_framing: bool = True,
        save_timeline: bool = True,
    ) -> dict:
        """
        Full HMRS pipeline for a single video.

        Steps:
          1. Load & encode dictionaries (with optional CCTV framing)
          2. Dense pre-sampling at interval=pre_sample_interval
          3. Contrastive ratio scoring per frame
          4. Tier assignment and temporal re-sorting
          5. Grid packing
          6. Visualization outputs

        Returns:
            sampled : dict with keys high_res / mid_res / low_res,
                      each containing frames, indices, scores, resolution
        """
        os.makedirs(output_dir, exist_ok=True)
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Step 1 — dictionaries
        self.load_dictionaries(anomaly_dict_file, normal_dict_file, use_framing)

        # Step 2 — dense pre-sampling
        frames, frame_indices = self.extract_frames(video_path)

        # Step 3 — contrastive scoring
        scores = self.compute_contrastive_scores(frames)

        # Step 4 — tier assignment
        sampled, scores_norm = self.assign_tiers(frames, frame_indices, scores)

        # Step 5 — grid packing (returns packed tiles, stored separately)
        packed = self.pack_grids(sampled)
        sampled["packed"] = packed

        # Step 6 — visualizations
        vis_path = os.path.join(
            output_dir, f"{video_name}_hmrs_tiers_{timestamp}.png")
        self.create_visualization(sampled, vis_path, video_name)

        if save_timeline:
            tl_path = os.path.join(
                output_dir, f"{video_name}_hmrs_timeline_{timestamp}.png")
            self.create_score_timeline(
                frame_indices, scores_norm, scores, sampled, tl_path, video_name)

        return sampled


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="TVAR-HMRS Hierarchical Multi-Resolution Frame Sampler"
    )
    parser.add_argument("--video",          required=True,
                        help="Path to input video file")
    parser.add_argument("--anomaly_dict",   default=os.path.join(os.path.dirname(__file__), "..", "prompts", "anomaly_actions.txt"),
                        help="Path to anomaly prompts .txt file")
    parser.add_argument("--normal_dict",    default=os.path.join(os.path.dirname(__file__), "..", "prompts", "normal_actions.txt"),
                        help="Path to normal prompts .txt file")
    parser.add_argument("--output_dir",     default="output",
                        help="Directory for output visualizations")
    parser.add_argument("--high_res_blocks", type=int, default=3)
    parser.add_argument("--mid_res_blocks",  type=int, default=4)
    parser.add_argument("--low_res_blocks",  type=int, default=3)
    parser.add_argument("--base_resolution", type=int, default=448)
    parser.add_argument("--pre_sample_interval", type=int, default=16,
                        help="Extract one frame every N frames (default: 16)")
    parser.add_argument("--token_budget",    type=int, default=None,
                        help="Optional: report whether config fits token budget")
    parser.add_argument("--no_framing",     action="store_true",
                        help="Disable CCTV-style prompt framing")
    parser.add_argument("--no_timeline",    action="store_true",
                        help="Skip score timeline plot")
    args = parser.parse_args()

    sampler = HierarchicalFrameSampler(
        high_res_blocks      = args.high_res_blocks,
        mid_res_blocks       = args.mid_res_blocks,
        low_res_blocks       = args.low_res_blocks,
        base_resolution      = args.base_resolution,
        pre_sample_interval  = args.pre_sample_interval,
        token_budget         = args.token_budget,
    )

    sampler.process_video(
        video_path        = args.video,
        anomaly_dict_file = args.anomaly_dict,
        normal_dict_file  = args.normal_dict,
        output_dir        = args.output_dir,
        use_framing       = not args.no_framing,
        save_timeline     = not args.no_timeline,
    )


if __name__ == "__main__":
    main()