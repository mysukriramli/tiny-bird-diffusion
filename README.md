---
language: en
license: mit
tags:
- bioacoustics
- audio-classification
- protoclr
- unsupervised-learning
- umap
metrics:
- clustering_density
pipeline_tag: audio-classification
---

# 🦅 Autonomous Bioacoustic Intel Agent & Interactive Jukebox

Welcome to the central model hub registry for the **Maximized Global Bioacoustic Pipeline**. This repository acts as the lightweight telemetry layer housing optimized neural embedding anchors, geometric coordinate boundaries, and species indices trained over a dense global avian distribution dataset.

Instead of running heavy, costly cloud computing instances, this project implements a highly efficient, decoupled edge computing design pattern. Live audio inputs are mapped client-side directly against the pre-compiled biological cluster boundaries stored securely right here on this repository.

---

## 🚀 Complete Application Portal

All interactive classification tools, digital signal processing layers, and end-user jukebox interfaces have been consolidated into a single, unified pipeline application workspace. Click the official launch badge below to initialize the system runtime:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1EL5VS_vAKvojPf5UPuQVFbK5gkgP51hB?usp=sharing)

---

## 🛠️ Integrated Core Features

When you open the unified application notebook, you gain instant access to two distinct software modules running concurrently in your runtime memory:

### 1. 🎙️ DSP-Enhanced Live Microphone Classification
* **Hardware-Level Optimization:** Harnesses browser-side digital signal processing (`autoGainControl`, `noiseSuppression`, `echoCancellation`) to actively amplify faint target signals while dropping background room reflections or environmental static.
* **Peak Volume Normalization:** Automatically scales incoming waveform peaks up to 100% vector capacity before forwarding vectors to the neural engine, preventing low-amplitude math degradation.
* **Strict False Positive Rejection:** Leverages an aggressive geometric Euclidean proximity filter (`Fail Limit: 0.8`) to safely declare ambiguous room noises or human speech as `NO BIRD DETECTED` rather than forcing an inaccurate taxonomic match.

### 2. 🎵 168-Species Scroll-Tab Jukebox
* **Native Byte Streaming:** Bypasses standard backend serialization bottlenecks to tap directly into raw data packets dynamically.
* **Alphabetical Scroll Selection:** An interactive dropdown interface built using `ipywidgets` allowing users to seamlessly scroll through 168 entirely unique global species.
* **On-Demand Memory Playback:** Strips, normalizes, and re-inflates targeted binary files directly in your browser, generating an instant, interactive HTML5 playback controller strip.

---

## 🧬 Repository Asset Architecture

The compiled weights hosted under the `Files and versions` tab contain the underlying structural parameters consumed by the application notebook:

* `trained_cluster_brain.joblib`: Contains the pre-fit multi-dimensional **UMAP coordinates** and **HDBSCAN mathematical density boundaries** tracking 149 distinct biological clusters.
* `acoustic_atlas_metadata.csv`: The primary data dictionary mapping vector tracking identifiers directly to verified scientific taxonomy classifications.

---

## 🚀 Production Roadmap: Robust Data Augmentation
> ### ⚠️ The Real-World Challenge: Domain Shift
> When transitioning from a prototype to a commercial smartphone application (competing directly with industry standards like Cornell's Merlin bird app), training purely on pristine, studio-quality wildlife recordings creates a severe data distribution mismatch. Real-world users record audio using cheap smartphone microphones inside reflective environments filled with city static. 

To bridge this gap and engineer an production-grade model, the next phase requires implementing **In-Pipeline Data Augmentation**. Instead of feeding the transformer clean audio vectors, we intentionally corrupt the training data before it hits the Vision Transformer layers. This forces the neural network to ignore environmental noise and focus strictly on underlying biological frequency shapes.

| Augmentation Strategy | Technical Implementation Mechanism | Operational Objective |
| :--- | :--- | :--- |
| **Additive White Noise** | Inject Gaussian white noise arrays directly into the audio tensors at variable Signal-to-Noise Ratios (SNRs) using `torch.randn_like(waveform)`. | Simulates wind rustle, rain interference, and atmospheric outdoor friction. |
| **Convoluted Reverb** | Convolve the raw bird audio waveforms with real-world Impulse Response (IR) files representing physical spaces via `torchaudio.functional.fftconvolve`. | Digitally simulates sound waves bouncing off hard bedroom walls or tree canopies, neutralizing acoustic room coloration. |
| **Dynamic Low-Pass Filtering** | Apply biquad low-pass frequency cuts (`torchaudio.functional.lowpass_biquad`) with randomized cutoff frequencies between 4kHz and 8kHz. | Artificially muffles high-frequency harmonics to match the hardware response limits of budget phone microphones. |

By building this synthetic adversarial environment during training, the model develops high acoustic resilience, allowing it to easily map heavily distorted physical microphone sounds directly back to their true digital coordinates.

---
*Developed as a high-purity, decoupled machine learning architecture.*
