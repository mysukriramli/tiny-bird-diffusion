---
language:
- en
license: mit
tags:
- bioacoustics
- audio-classification
- bird-sound-identification
- digital-signal-processing
- dsp
- protoclr
- unsupervised-learning
- umap
- hdbscan
- data-augmentation
- audio-transformers
- pytorch
datasets:
- ilyassmoummad/Xeno-Canto-6s-16khz
metrics:
- clustering_density
pipeline_tag: audio-classification
library_name: pytorch
co2_eq_emissions:
  emissions: 0.01
---

# 🦅 Global Bioacoustic Audio Classification Engine & Interactive Avian Jukebox

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1EL5VS_vAKvojPf5UPuQVFbK5gkgP51hB?usp=sharing)
[![Model Registry: PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch)](https://huggingface.co/sukriramli/tiny-bird-diffusion)
[![Ecosystem: Global Eco-Acoustics](https://img.shields.io/badge/Ecosystem-Global_Eco--Acoustics-green)](https://xeno-canto.org)

This open-source machine learning repository hosts a **Decoupled Bioacoustic Artificial Intelligence Pipeline** designed for automated wild avian species identification, semantic frequency clustering, and on-demand audio streaming.

By utilizing self-supervised **Vision Transformers (ProtoCLR)** combined with multi-dimensional manifold learning algorithm arrays (**UMAP / HDBSCAN**), this system maps wild audio waveforms into an interactive, high-density geometric coordinate map spanning **168 unique biological species** and **149 autonomous eco-acoustic clusters**.

---

## 🔍 Core Machine Learning Architecture

```
[Live Microphone / Jukebox Audio Input]
                  │
                  ▼
   [DSP Noise Filters & Dynamic Energy VAD]
                  │
                  ▼
     [ProtoCLR Vision Transformer] -> Extracts 512-D Latent Embeddings
                  │
                  ▼
         [UMAP Decomposition]    -> Reduces Dimensionality to 2D Coordinates
                  │
                  ▼
     [HDBSCAN Density Profiler]  -> Maps Target Vector to Biological Class
```

---

## 🛠️ Integrated System Capabilities

### 1. 🎙️ Real-Time DSP Microphone Classification Agent
* **Digital Signal Processing (DSP):** Utilizes hardware-level browser processing layers—including `autoGainControl`, `noiseSuppression`, and `echoCancellation`—to strip room echoes and isolate target signals over ambient noise floors.
* **Intelligent Energy Voice Activity Detector (VAD):** Employs an automated, sliding-window amplitude tracking script that captures 6 seconds of streaming data and extracts the peak continuous 3-second biological wave slice, bypassing initial track silence.
* **Strict Safety Distance Guard:** Implements a strict mathematical Euclidean proximity boundary gate (`Fail Limit: 0.8`) to accurately classify environmental artifacts as `NO BIRD DETECTED` rather than generating false-positive taxonomic assignments.

### 2. 🎵 168-Species Global Streaming Jukebox
* **On-Demand Archive Bypassing:** Employs low-level Python network streaming hooks to parse metadata indexes without downloading massive multi-gigabyte source dataset archives.
* **Native HTML5 Media Injection:** Resolves unique Xeno-Canto sound registration tokens dynamically from database CSV dictionaries to serve real-time, interactive stream wrappers directly to client UI components.

---

## 📊 Telemetry and Real-World Domain Validation

| Operational Testing Profile | Input Stream Channel | Target Mapping Accuracy | System Development Status |
| :--- | :--- | :--- | :--- |
| **Direct Digital Vector Injection** | Pure Data Shard Bitstream | **~100% Deterministic** | Production-Ready / Fully Verified |
| **Live Microphone Array Capture** | Physical Ambient Speakers | **Variable (Acoustic Domain Shift)** | Experimental / In Active Optimization |

### 🧪 Overcoming Acoustic Domain Shift via Data Augmentation
To resolve hardware-level **Acoustic Coloration** (where phone/laptop speakers distort frequency bands and wall reflections smear mel spectrogram visual layouts), the cloud-streaming data pipeline features an inline data corruption model simulating physical field acoustics:
* **White Noise Convolution:** Adds a `0.008` Gaussian static overlay to simulate environmental wind friction.
* **Convoluted Echo Reverb:** Generates a 60-millisecond audio frame delay buffer to mimic indoor wall reflection dynamics.
* **Biquad Low-Pass Muffling:** Dynamically clips audio high-frequencies at `4500Hz` to simulate low-performance mobile microphone hardware constraints.

---

## 📁 Documented Repository Assets

* `trained_cluster_brain.joblib`: Python dictionary package containing the pre-fit multi-dimensional UMAP manifold transformers and HDBSCAN mathematical coordinate boundaries.
* `acoustic_atlas_metadata.csv`: Normalized relational datatables mapping deep network vector identifiers directly to scientific taxonomy classifications.

---
### 🤖 Crawler Semantics and Semantic Graph Index
* **Primary Search Intents:** Python audio classification, bird sound identification AI, self-supervised bioacoustics, UMAP dimensional reduction, HDBSCAN audio clustering, PyTorch Mel Spectrogram processing.
* **Geographical Application:** Scaled for global ecosystem deployments using Xeno-Canto repository data structures. Optimized for high-speed performance across edge networks.
