# ios_tse_models

CoreML ports of target-speaker-extraction models for the iOS noise-cancellation feature.

## Status

| Model | License | Source | Status |
|---|---|---|---|
| TD-SpeakerBeam | Apache-2.0 | [BUTSpeechFIT/speakerbeam](https://github.com/BUTSpeechFIT/speakerbeam) | Feasibility spike complete — see [FEASIBILITY_REPORT.md](FEASIBILITY_REPORT.md) |
| USEF-TSE | Apache-2.0 | [ZBang/USEF-TSE](https://github.com/ZBang/USEF-TSE) | Not yet attempted |

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install torch torchaudio coremltools onnx onnxruntime numpy soundfile librosa asteroid asteroid-filterbanks
git clone https://github.com/BUTSpeechFIT/speakerbeam.git
```

## Scripts

- `scripts/01_load_and_forward.py` — load pretrained TD-SpeakerBeam, verify PyTorch forward pass on bundled example audio.
- `scripts/02_export_onnx.py` — ONNX export of `aux_encoder` + `extractor` submodels.
- `scripts/04_export_coreml_clean.py` — CoreML mlprogram export (the working version).
- `scripts/05_validate_quality.py` — end-to-end SI-SDR + latency benchmark on real audio.

## Architecture

The pretrained model is split into two CoreML packages for deployment:

```
enrollment (3s)  -> aux_encoder.mlpackage  -> embedding (256-d)        [run once at enrollment]
(mixture chunk, embedding) -> extractor.mlpackage -> cleaned chunk     [run per chunk at runtime]
```
