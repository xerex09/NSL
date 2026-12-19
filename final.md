Training-free, rotation-robust DTW retrieval on 3D hand landmarks, for both tasks.

Preprocessing
- Hand-sign trimming: drop leading/trailing frames where no hand is detected (margin 5 frames, min length 8).
- Per-frame unit finger-bone directions (20 bones x 2 hands).

Features (two views, fused)
- xy: bone directions in image x,y.
- palm: bone directions in a palm-local 3D frame built from the wrist and the index, middle and pinky MCP joints. This is invariant to rigid 3D rotation, which is needed because the test clips are in a different camera frame from training (hand and pose wrist estimates disagree by about 2.1 shoulder widths in test vs about 0.06 in train).

Matching
- Each clip is resampled to a fixed length: L=32 (band 8) for Task 2 and L=64 (band 16) for Task 1.
- Sakoe-Chiba banded DTW (numba) against every labelled clip.
- Distances are z-normalised per view and fused (palm weight 0.5).
- CSLS hubness correction (k=5).

Task 1 (translation): output the training phrase of the nearest gallery clip.
Task 2 (recognition): output the label of the nearest gallery clip.
Gallery = all labelled training clips. No neural network is used for the final predictions.

Validation (single hold-out split, not 5-fold; Task 1 uses 42 clips, Task 2 uses 170)
- Clean queries: S_T1 0.196, S_T2 0.182, S_final 0.189.
- Queries with a simulated test-like 3D camera shift: S_T1 0.173, S_T2 0.178, S_final 0.175.

Environment variables for reproduction: NSL_DATA_DIR=trimmed-final-public. Run pipeline.py in this folder (about 2 minutes, needs numba)