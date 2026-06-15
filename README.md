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

## Workflow & Reproducibility

### Phase 1: Conversion & Validation (Feasibility Spike — COMPLETE)

This validates that the PyTorch model converts to CoreML with acceptable quality loss.

```bash
cd /Users/miguel/Developer/rumi/ios_tse_models
python3.11 -m venv .venv
.venv/bin/pip install torch torchaudio coremltools onnx onnxruntime numpy soundfile librosa asteroid asteroid-filterbanks
git clone https://github.com/BUTSpeechFIT/speakerbeam.git

# 1. Sanity check: load pretrained model and forward on PyTorch
.venv/bin/python scripts/01_load_and_forward.py

# 2. Export to ONNX
.venv/bin/python scripts/02_export_onnx.py

# 3. Export to CoreML (the working version with asteroid patches)
.venv/bin/python scripts/04_export_coreml_clean.py

# 4. Validate end-to-end: SI-SDR + latency benchmark
.venv/bin/python scripts/05_validate_quality.py
```

**Output:** `exports/aux_encoder.mlpackage`, `exports/extractor.mlpackage`  
**Metrics:** SI-SDR +14.85 dB (CoreML) vs +16.20 dB (PyTorch), 19.5 ms/chunk latency

### Phase 2: Full End-to-End Workflow (Integration — TODO)

The complete pipeline for target speaker extraction with STT & evaluation:

#### 1. **Recording & Enrollment**
Record a 3-second enrollment clip from the target speaker (e.g., "Enroll me in the system").
```bash
# User records into microphone (16 kHz audio preferred)
enrollment_audio.wav  (3 seconds)
```

#### 2. **Generate Speaker Embedding**
Run the enrollment audio through `aux_encoder.mlpackage` to produce a 256-d embedding (run once per user).
```python
# Pseudocode (Swift on iOS in production)
enrollment_embedding = aux_encoder.mlpackage(enrollment_audio)  # (1, 256)
# Store embedding in Keychain for later use
```

#### 3. **Generate Test Mixture Audio**
Simulate a multi-speaker scene (target + interferers). In practice, this is real-world recording; for testing:
```bash
# Concatenate target speech + background noise + other speakers
mixture_audio.wav  (e.g., 30 seconds @ 8 kHz)
```

#### 4. **Run Target Speaker Extraction**
Stream the mixture through `extractor.mlpackage` in 1-second chunks, using the stored embedding.
```python
# Pseudocode (per 1s chunk)
cleaned_chunk = extractor.mlpackage(mixture_chunk, enrollment_embedding)  # (1, 1, 8000)
# Concatenate cleaned chunks to reconstruct full audio
cleaned_audio.wav
```

**Output:** `cleaned_audio.wav` (background and interferers removed)

#### 5. **Speech-to-Text (STT)**
Pass the cleaned audio through on-device ASR (e.g., Apple SpeechAnalyzer, WhisperX on backend).
```bash
# On-device iOS: SpeechAnalyzer
transcript = STT(cleaned_audio.wav)
```

#### 6. **Evaluation**
Compare extracted output quality metrics:
- **SI-SDR (Signal-to-Interference + Noise Ratio):** measure separation quality
- **WER (Word Error Rate):** compare STT accuracy on cleaned vs. original mixture
- **Latency:** measure real-time factor (RTF) on target device

```python
# Pseudocode
si_sdr = calculate_si_sdr(cleaned_audio, reference_target)
wer = calculate_wer(transcript_cleaned, transcript_original)
rtf = total_processing_time / audio_duration
```

---

## Scripts Reference

- `scripts/01_load_and_forward.py` — Load pretrained TD-SpeakerBeam, verify PyTorch forward pass on bundled example audio.
- `scripts/02_export_onnx.py` — Export `aux_encoder` + `extractor` submodels to ONNX.
- `scripts/04_export_coreml_clean.py` — **[Working version]** Export to CoreML mlprogram with asteroid patches.
- `scripts/05_validate_quality.py` — End-to-end SI-SDR + latency benchmark on real audio.
- `scripts/06_test_cli.py` — CLI testing harness (TODO: full workflow integration).

## Architecture

The pretrained model is split into two CoreML packages for deployment:

```
[Enrollment Phase — run once]
enrollment_audio (3s @ 8kHz)  → aux_encoder.mlpackage  → embedding (1, 256)

[Extraction Phase — run per chunk]
mixture_chunk (1s @ 8kHz) + embedding (1, 256)  → extractor.mlpackage  → cleaned_chunk (1, 1, 8000)
```

**Key metrics:**
- Model size: 6.7 M parameters (aux: 6.4 MB + extractor: 19 MB after CoreML mlprogram)
- Latency: 19.5 ms avg per 1s chunk (26 ms p95) on Apple Neural Engine
- Real-time factor: 0.020× (50× faster than real-time)
