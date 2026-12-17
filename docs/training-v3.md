# TarkiZ V3 training

From PowerShell in mywork-YOLO, start a new run once.

```powershell
.\.venv\Scripts\python.exe src/mywork_yolo/train.py --v3
```

The first run writes experiments/tarkiz_v3_pretrained/live.html and opens it automatically. Add --no-browser to skip opening the page. The dashboard refreshes every 15 seconds during training and updates graphs after validation. Reopen or refresh a paused tab after resuming.

Use one command at a time from the project directory. Request a pause in a second terminal and wait for confirmation in the training terminal before shutting down.

```powershell
.\.venv\Scripts\python.exe src/mywork_yolo/train.py --v3 --pause
.\.venv\Scripts\python.exe src/mywork_yolo/train.py --v3 --status
.\.venv\Scripts\python.exe src/mywork_yolo/train.py --v3 --resume
```

Always include --v3. Controls select the latest V3 run. Starting again without --resume creates a separate run. Resume uses weights/last.pt from the last completed epoch. A crash during an epoch can lose that epoch. Completed runs are finalized. The weights directory also contains best.pt for validation improvements and epoch_010.pt, epoch_020.pt and so on.

## Settings and evaluation

[YOLO11n release](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt) is already stored in models/yolo11n.pt. The launcher verifies its release SHA-256 before starting a new run. Training uses local files, CUDA, batch 4, 640 px, full precision, light augmentation, seed 42 and at most 100 epochs with patience 20. Remaining epochs are an upper bound.

Compare mAP50 and mAP50–95 with V2 on the same repaired validation list (851 images, 5,397 boxes). This includes 148 single-person crops, so also inspect classroom predictions separately. Only nine standing boxes are present in validation. Keep test data reserved for final evaluation.

## Data choices

The original class IDs 0–7 are unchanged. See dataset/v3/counts.json for counts and dataset/v3/sources.csv for image provenance. The split uses 2,226 unique training images. The builder checked decoded RGB hashes against the held-out manifest. Near duplicates and missing annotations can still exist.

- All 376 Kaggle1 training images provide all eight categories across the source. Only this source supplies using_device. Mywork and SCD were excluded because their device boxes often target hands or devices.
- 1,200 SCB5 frames prioritize exact matches with Bow. Bow class 1 becomes turn_head (ID 5) only on identical image bytes, adding 4,536 boxes. Other Bow classes are excluded.
- 300 Kai images containing standing retain the full frame with all mapped boxes. No standing tiles.
- 350 Sojib images containing sleep exclude frames with any box covering 40% or more of the frame. This is a size heuristic.
- Kaggle2 close-ups are excluded from training. No turn_around, repeated images for balancing, or fixed class quotas.

The sources cover different subsets of behaviors. A visible action may still be unlabeled. For the next audit, prioritize missing student-level device and standing labels and review reading versus writing. Looking forward alone cannot establish attention.

The dataset is already built. To reproduce it with the existing local pool, archives, original splits and repaired validation list, run `.\.venv\Scripts\python.exe src/mywork_yolo/build_v3.py` only while training is inactive.

## Optional weighted transfer learning run

Replace --v3 with --v3-weighted in every command above, including pause, resume and status. This separate run uses experiments/tarkiz_v3_weighted and the same pretrained YOLO11n weights, data, augmentation and validation settings. It sets cls_pw=0.35, weighting each class's classification loss by its training box count raised to -0.35 and normalizing to mean one. This affects positive and negative terms. It does not duplicate images or fix missing labels. Compare per-class recall, precision and AP against plain V3 before choosing a winner.
