<div align="center">

# TVAR-HMRS

### Towards Comprehensive Video Anomaly Understanding:<br>A Large-Scale Benchmark and Multimodal Large Language Model

**[Muaz Al Radi](mailto:100059660@ku.ac.ae) · [Sajid Javed](mailto:sajid.javed@ku.ac.ae)**  
Khalifa University of Science and Technology, United Arab Emirates

[Dataset](#virat-dataset) · [Getting started](#getting-started) · [Inference](#inference) · [Models](#trained-models) · [Citation](#citation)

</div>

TVAR-HMRS combines **Temporal Video Anomaly Reasoning** with **Hierarchical Multi-Resolution Sampling**. The accompanying **ViRAT** benchmark covers anomaly detection and localization, temporal reasoning, and hierarchical activity understanding through nine video question-answering tasks.

<p align="center"><img src="assets/overview.png" width="100%" alt="Overview of the TVAR-HMRS framework"></p>

> **Initial release:** dataset annotations, prompt dictionaries, a rank-based HMRS sampling utility, and an inference example. **Trained model checkpoints will be shared soon.**

## ViRAT dataset

| Split | Videos | QA pairs |
| :--- | ---: | ---: |
| Train | 5,443 | 48,987 |
| Test | 1,051 | 9,459 |
| **Total** | **6,494** | **58,446** |

Each video has one QA pair for each of nine tasks. The released splits have **no overlapping video filenames**.

**Data quality:** the original files contain 52 empty reference answers in training and 2 in testing. These are preserved unchanged and listed in the [quality report](data/quality_report.json).

| Task group | Tasks | Train QA | Test QA |
| :--- | :--- | ---: | ---: |
| Video anomaly understanding | Classification; temporal localization | 10,886 | 2,102 |
| Temporal reasoning | Cause; main action; immediate result; long-term implication | 21,772 | 4,204 |
| Hierarchical reasoning | Atomic actions; micro-interactions; composite action | 16,329 | 3,153 |

**Downloads:** [Train JSONL.gz](data/train.jsonl.gz) · [Test JSONL.gz](data/test.jsonl.gz) · [Readable examples](data/example.jsonl) · [Format and checksums](data/README.md)

The archives contain the exact supplied `output_New_Train_Set.jsonl` and `output_New_Test_Set.jsonl` files, compressed without changing their records. They can be read directly by the included scripts; no Git LFS setup is needed. `TVAR` and `TVAR-210k` occur in earlier development filenames; **ViRAT is the manuscript's benchmark name, and this release contains 58,446 QA pairs**.

<p align="center"><img src="assets/dataset_pipeline.png" width="100%" alt="Multi-granular caption and question-answer construction pipeline"></p>

### Source videos

This repository distributes **QA annotations**, not the underlying videos. Obtain the source videos from [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) and [XD-Violence](https://roc-ng.github.io/XD-Violence/), following their respective access and reuse conditions. The `video` field refers to the original video filename.

## Getting started

Clone or download this repository, then run the dataset tools with Python 3.10 or later. These commands use only the Python standard library:

```bash
git clone https://github.com/MR81224/TVAR-HMRS.git
cd TVAR-HMRS
python scripts/dataset.py stats
python scripts/dataset.py validate
```

To recover the original uncompressed filenames:

```bash
python scripts/dataset.py unpack --output-dir data/unpacked
```

To explore HMRS, install the sampling dependencies in your own environment:

```bash
pip install -r requirements.txt
python scripts/hmrs.py --video /path/to/video.mp4 --output_dir outputs/hmrs
```

The sampler saves a frame-selection visualization and score timeline. Its CLI exposes the high-, medium- and low-resolution block counts and the dense pre-sampling interval. Medium-resolution frames are packed into 2×2 grids; low-resolution frames into 4×4 grids.

The supplied utility uses the **contrastive anomaly/normal dictionary scoring variant**, with frame ranking followed by resolution assignment. The initial code package is not a claim that every reported experiment can already be reproduced. Its token-budget report assumes InternVL2's 14-pixel patches and 0.5 spatial downsampling; actual model tokenization depends on the backend.

## Inference

The inference example accepts a compatible pretrained model ID or a local checkpoint. Install vLLM in a suitable GPU environment:

```bash
pip install -r requirements-inference.txt
python scripts/inference.py \
  --model OpenGVLab/InternVL2-2B \
  --dataset data/test.jsonl.gz \
  --video-root /path/to/ucf-crime/videos \
  --video-root /path/to/xd-violence/videos \
  --sampling uniform --num-frames 8 \
  --limit 9 --output outputs/example_predictions.csv
```

To use the included sampler, replace `--sampling uniform --num-frames 8` with `--sampling hmrs`. A pretrained baseline is **not** the trained TVAR-HMRS model. Use the released trained checkpoint with `--model` when it becomes available.

Video roots are searched recursively, so local drive paths do not need to be edited into the code. Missing or ambiguous videos stop the run instead of producing text-only predictions. Outputs contain the question, reference answer and prediction for each record. Full GPU model inference has not been revalidated as part of this initial packaging release; model/version support follows your vLLM installation.

## Trained models

**Coming soon.** Checkpoint links will be added here and at:

**https://github.com/MR81224/TVAR-HMRS**

## Repository layout

```text
TVAR-HMRS/
├── README.md
├── data/                     # Train/test archives, examples and data description
├── scripts/
│   ├── dataset.py            # Statistics, validation and lossless unpacking
│   ├── hmrs.py               # Frame ranking, resolution assignment and visualization
│   ├── inference.py          # Video-QA inference example
│   └── model_backend.py      # vLLM wrapper from the project inference code
├── prompts/                  # Anomaly and normal action dictionaries
├── assets/                   # Figures from the manuscript
├── requirements.txt          # Sampling dependencies
└── requirements-inference.txt
```

<details>
<summary><b>More figures: model, motivation and qualitative examples</b></summary>

### Model

![TVAR-HMRS model](assets/model.png)

### Motivation

![Anomaly understanding and hierarchical sampling](assets/motivation.png)

### Qualitative examples

![Qualitative comparison](assets/qualitative.png)

</details>

## Citation

Please cite the accompanying manuscript when using this work. Publication details will be updated when available; no journal acceptance is implied.

```bibtex
@misc{alradi2026tvarhmrs,
  title = {Towards Comprehensive Video Anomaly Understanding: A Large-Scale Benchmark and Multimodal Large Language Model},
  author = {Al Radi, Muaz and Javed, Sajid},
  year = {2026},
  note = {Manuscript},
  url = {https://github.com/MR81224/TVAR-HMRS}
}
```

## Acknowledgements and contact

We acknowledge [Holmes-VAU](https://github.com/pipixin321/HolmesVAU), [InternVL](https://github.com/OpenGVLab/InternVL), [OpenCLIP](https://github.com/mlfoundations/open_clip) and [vLLM](https://github.com/vllm-project/vllm), and the providers of the underlying video datasets. See [third-party notes](THIRD_PARTY_NOTICES.md) and [code provenance](code_provenance.json).

Corresponding author: **Muaz Al Radi** — [100059660@ku.ac.ae](mailto:100059660@ku.ac.ae).  
Sajid Javed — [sajid.javed@ku.ac.ae](mailto:sajid.javed@ku.ac.ae).
