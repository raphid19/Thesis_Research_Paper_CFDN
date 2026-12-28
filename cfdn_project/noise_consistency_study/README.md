# Noise-consistency study (YOLO26s, WIDER FACE)

Question: does image noise hurt YOLO26s's NMS-free one-to-one head more than its one-to-many head, and can a training-only clean-to-noisy feature consistency loss close that gap? The deployed model stays a stock YOLO26s (zero inference overhead).

## Files

| File | What it is |
|---|---|
| `ncs_data.py` | Downloads (checksummed), WIDER FACE to YOLO with every valid face kept, 500-image dev split, DARK FACE subset, per-session copy to Colab disk |
| `ncs_eval.py` | Official WIDER FACE Easy/Medium/Hard scoring, 16 test conditions, both heads from one forward pass, DARK FACE AP50 (all faces and faces of 20 px or more) |
| `ncs_train.py` | Training: noise made at full photo size on the GPU, consistency loss, logging, safeguards (no silent batch change, Albumentations off, plain checkpoints) |
| `Step0_noise_consistency.ipynb` | Step 0 (finished 2026-12-28): data build, baseline scoring, checks, pre-registration |
| `Train_noise_consistency.ipynb` | Starts or resumes one run per session: R1, R4, R3, R2, A0, R5 |
| `results/preregistration.json` | Plan fixed before any training result (copy it here from Drive) |

## Workflow

1. Edit the `.py` files here (VS Code).
2. Upload a changed file to Drive `CFDN_YOLO/noise_consistency_study/code/` with "Replace existing file".
3. The training notebook copies the code from Drive and stops if it differs from the pre-registered version, unless the change is recorded in `results/deviations.json` (Cell 2b).

Data, weights and runs live on Google Drive only (see `.gitignore`). Ultralytics is pinned to 8.4.51.
