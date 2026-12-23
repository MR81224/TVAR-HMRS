# ViRAT annotations

The release contains 58,446 instruction-following video question-answer pairs for 6,494 source-video filenames. The files were explicitly selected by the authors from their final dataset folder.

| Archive | Original filename after unpacking | Videos | QA pairs |
| --- | --- | ---: | ---: |
| `train.jsonl.gz` | `output_New_Train_Set.jsonl` | 5,443 | 48,987 |
| `test.jsonl.gz` | `output_New_Test_Set.jsonl` | 1,051 | 9,459 |

The gzip archives decompress byte-for-byte to the original files. [manifest.json](manifest.json) records uncompressed SHA-256 checksums, byte sizes and task counts. `example.jsonl` contains the first test video's nine records for convenient inspection. It is a subset of the test split, not an additional evaluation split.

## Record format

Each UTF-8 JSONL line is one object:

```json
{
  "id": 0,
  "type": "Anomaly_Detection_and_Understanding",
  "task": "classification",
  "video": "Abuse028_x264.mp4",
  "conversations": [
    {"from": "human", "value": "<video>\n...original task instruction..."},
    {"from": "gpt", "value": "[Abuse]"}
  ]
}
```

This shortened schema example illustrates the structure. The complete original question and answer are in `example.jsonl` and the two archives.

- `id`: integer identifier, unique within its split; IDs can repeat across splits.
- `type`: task-group identifier, with original capitalization retained.
- `task`: one of the nine task identifiers listed below.
- `video`: original video filename; no local Windows or Linux path is required.
- `conversations`: the original human instruction and reference response. The `gpt` role names the reference-answer slot and does not identify which model generated it.

| Original `type` | Original `task` identifiers | Paper group |
| --- | --- | --- |
| `Anomaly_Detection_and_Understanding` | `classification`, `timestamp` | VAU |
| `Temporal_reasoning` | `cause`, `main_action`, `immediate_result`, `long_term_implication` | TR |
| `Part_whole` | `atomic_actions`, `micro_interactions`, `composite_action` | HR |

Each video occurs once per task (nine records). Training and test video-filename sets are disjoint. These checks establish annotation structure and filename isolation; they do not establish visual near-duplicate isolation or independently verify the answers against the videos.

## Reading without unpacking

```python
import gzip
import json

with gzip.open("data/train.jsonl.gz", "rt", encoding="utf-8") as stream:
    first_record = json.loads(next(stream))
print(first_record["video"], first_record["task"])
```

From the repository root:

```bash
python scripts/dataset.py validate
python scripts/dataset.py unpack --output-dir data/unpacked
```

The unpacking command verifies checksums before writing and refuses to overwrite existing files.

## Scope and source videos

`TVAR` / `TVAR-210k` are legacy development names. The benchmark is named ViRAT in the manuscript. The released count is **58,446 QA pairs**, not 210,000. The alternate `from_scratch_fixed` file, reasoning logs, reduced subsets and experimental intermediate files are not part of this release.

Raw videos are not redistributed. Obtain UCF-Crime and XD-Violence from their original providers and follow their access and reuse conditions. The descriptions and reasoning answers are research annotations and may contain errors. Correspondence: 100059660@ku.ac.ae.

## Known empty reference answers

The supplied files contain **52 empty reference answers in training** (25 `atomic_actions`, 27 `micro_interactions`) and **2 in testing** (one of each task). No questions or records were removed, filled or rewritten. The exact split, line, ID, video and task are recorded in [quality_report.json](quality_report.json).

`validate` verifies schema, split isolation, task coverage and source-byte checksums while reporting the preserved empty references. To fail explicitly on these content issues, use `python scripts/dataset.py validate --strict`. A successful structural/checksum check does not certify reference-answer quality.
