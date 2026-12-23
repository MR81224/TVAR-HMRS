# Third-party notes

This initial package selects the authors' supplied TVAR dataset and local HMRS/inference utilities. Source filenames, original source checksums and packaging changes are recorded in `code_provenance.json`. The dataset archives retain the original annotation bytes and contain no raw videos or model weights.

The surrounding research builds on Holmes-VAU and InternVL; the included inference wrapper uses vLLM, and the sampler uses OpenCLIP and PyTorch. Those projects, their model weights and the original source videos retain their own licenses and conditions. Download dependencies and source videos from the respective providers. This release does not relicense third-party materials or assign a new license to the authors' original code and annotations.

The supplied dictionaries are retained under their original research provenance (`GPT4AnomalyActions.txt` and `GPT4NormalActions.txt` in the project's HMRS folder), with only their filenames shortened for this release.
