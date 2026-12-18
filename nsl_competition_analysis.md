# Sign Language Competition Winning Models & Low-Resource NSL Adaptation

## 1. Overview of Major Sign Language Competitions

| Competition | Task | Input Modality | Winning / Top Architectures | Key Differentiator |
| :--- | :--- | :--- | :--- | :--- |
| **Google ASL Fingerspelling Recognition (Kaggle)** | Sequence-to-Text (CTC / Autoregressive) | MediaPipe Holistic landmarks | **Squeezeformer** encoder + 2-layer Transformer decoder | Temporal downsampling + SE blocks; `FingerDropout` & `TimeStretch` |
| **Google Isolated Sign Language Recognition (ISLR, Kaggle)** | Isolated Sign Classification (250 classes) | MediaPipe Holistic landmarks | **1D-CNN + Transformer / Conformer** | Lightweight depthwise-separable 1D-CNN stem + attention pooling |
| **ChaLearn Looking at People (SLR / SLT)** | Isolated & Continuous Sign Recognition / Translation | RGB + Pose / Skeleton | **ST-GCN** + Multi-Stream Fusion / Transformer | Explicit skeletal graph edges (`POSE_CONNECTIONS`, `HAND_CONNECTIONS`) |

---

## 2. Deep-Dive into Winning Architectures

### A. Squeezeformer (1st Place, ASL Fingerspelling)
Originally designed for Automatic Speech Recognition (ASR), **Squeezeformer** treats landmark sequences `(T, K, C)` like audio spectrograms:
1. **Temporal Downsampling (U-Net-like Squeeze)**: Reduces sequence length `T` early (e.g., stride-2 1D convs) to cut compute and remove frame-to-frame redundancy, then optionally upsamples for frame-level alignment.
2. **Squeeze-and-Excitation (SE) + Depthwise Separable Conv**: Captures local temporal motion (handshape transitions) with very few parameters.
3. **Multi-Head Self-Attention**: Models long-range dependencies across the entire sign/phrase.
4. **Multi-Branch Landmark Projection**: Separate linear/conv stems for `hands`, `pose`, and `face` before fusion.

### B. 1D-CNN + Transformer / Conformer (Top Solutions, ISLR)
For isolated signs:
1. **1D-CNN Stem**: Stacked depthwise-separable 1D convolutions with residual connections extract local spatio-temporal motifs.
2. **Conformer / Transformer Encoder**: 2–4 lightweight encoder layers with Pre-LayerNorm and DropPath.
3. **Attention Pooling + Cosine / ArcFace Head**: Instead of simple average pooling, learned attention pooling focuses on the active signing window (ignoring idle start/end frames), followed by an L2-normalized cosine-similarity classifier.

### C. ST-GCN (Spatial-Temporal Graph Convolutional Network)
- Uses the physical skeleton graph (`POSE_CONNECTIONS`, `HAND_CONNECTIONS` as in `mediapipe_connections.py`) to aggregate features across connected joints, followed by temporal 1D convolutions.
- Strong inductive bias when training data is scarce, because spatial connectivity is fixed rather than learned from scratch.

---

## 3. Landmark Filtering & Feature Engineering (Universal Winning Pattern)
Winning solutions **do not** use all 543 raw MediaPipe landmarks (468 face points add heavy noise and overfitting risk). Instead, they filter to **~130–145 informative keypoints**:
- **Hands**: All `21 + 21 = 42` keypoints.
- **Pose**: Upper-body & arm keypoints (shoulders, elbows, wrists, hips: ~12–16 keypoints).
- **Face**: Only lips, eyes, and nose/eyebrows (~40–76 keypoints), dropping cheeks/jawline.
- **Derived Features**: Torso-normalized coordinates + first-order velocity ($\Delta x, \Delta y$) + second-order acceleration ($\Delta^2 x, \Delta^2 y$).

---

## 4. Crucial Data Augmentations for Low-Resource Sign Data
Because our NSL dataset has **281** translation sequences and **1,737** recognition sequences across **1,498** classes, these competition-proven augmentations are essential:
1. **`FingerDropout`**: Randomly zero out subsets of hand/finger landmarks during training so the model does not overfit to a single joint.
2. **`TimeStretch` / Temporal Resampling**: Resample sequences by `0.7x–1.3x` to simulate different signing speeds.
3. **Spatial Affine**: Small random 2D/3D rotations ($\pm 10^\circ$), scaling (`0.9x–1.1x`), and translation.
4. **Temporal Masking / Cutout**: Mask random contiguous frame spans (like SpecAugment).
5. **Mirroring (Horizontal Flip)**: Flip `x` coordinates and swap `left_hand` $\leftrightarrow$ `right_hand` (doubles effective data for symmetric/non-handedness-sensitive signs).

---

## 5. Adaptation Roadmap for AIDA 2026 NSL

| Component | Task 1: Translation (`281` seqs) | Task 2: Recognition (`1,737` seqs, `1,498` classes) |
| :--- | :--- | :--- |
| **Shared Backbone** | Lightweight **Squeezeformer** or **1D-CNN + Transformer** (2–3 layers, `d_model=128` or `192`) trained jointly on T1 + T2 landmarks. | Same shared backbone. |
| **Task Head** | **Avoid** training a large autoregressive Transformer decoder from scratch (will overfit 281 phrases). Use either **CTC** on subwords/characters, **retrieval-augmented / nearest-neighbor** over learned pose embeddings, or a **frozen/LoRA-tuned multilingual LLM/mT5** conditioned on pose embeddings. | **Cosine-similarity / Prototype head** (or ArcFace with low scale) so 1-shot/few-shot classes are represented cleanly without weight-norm collapse. |
| **Validation** | Signer-aware or K-Fold CV scored with `metric.py` (`0.40 BLEU-4 + 0.30 ROUGE-L + 0.30 ChrF++`). | Stratified/Signer-aware CV scored with `metric.py` (`0.40 Acc + 0.60 Macro F1`). |
