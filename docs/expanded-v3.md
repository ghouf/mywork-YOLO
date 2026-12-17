# Expanded V3 classroom split

Run from mywork-YOLO with the existing offline environment.

~~~powershell
.\.venv\Scripts\python.exe src/mywork_yolo/train.py --expanded
~~~

Use the same command with --pause, --status or --resume. The dashboard and weights are under experiments/tarkiz_expanded. This separate run uses pretrained YOLO11n, cls_pw=0.35 and the V3 light augmentation settings.

## Training data

Use dataset/expanded/data.yaml. Its train.txt lists 2,226 unchanged V3 images followed by 392 new training images. The directory alone contains only candidate additions including rejected images. Never point a trainer at the directory. The 851 repaired validation images are unchanged. Test images were used only for duplicate screening. See counts.json for totals and sources.csv for the additions and their decoded RGB SHA-256 hashes.

| Source | Added frames | Mapping to V3 |
|---|---:|---|
| [Symooomzip, Mohammed Fakir](https://github.com/Symooomzip/student-behavior-detection-yolov8) | 15 | 2 hand raised to 0, 3 phone to 6, 4 sleeping to 3. Distracted and concentrating are omitted. The repository includes an MIT license. |
| [Mywork V5](https://universe.roboflow.com/mywork-lkwz4/student-behaviour-detection-neazg/dataset/5) via [Kaggle](https://www.kaggle.com/datasets/youssefehab23/student-behaviour-detection-v5i-yolov8), CC BY 4.0 | 27 | Source 0 Using_phone must have one eligible enclosing student box from bend 1 or upright 10. Use that student's box for class 6. Standalone phone 5 is ignored. Sleep 8 maps to 3. The builder also supports 4 to 0 and 11 to 7. |
| [Kai](https://www.kaggle.com/datasets/kaiyueyyds/dataset-of-student-classroom-behavior) | 26 | Unused full frames from the screened local pool. Source 5 standing to 4. Keep existing mapped co-labels. |
| [Sojib](https://www.kaggle.com/datasets/mdsojibsheikh75/classroom-student-behavior) | 324 | Unused frames from the screened local pool. Source 2 sleep to 3. Keep existing mapped co-labels. |

See dataset-guide.md for the earlier pool mappings. The unannotated exam and mobile suspect downloads were excluded. SCD phone/hand boxes were excluded. No oversampling was used.

## Checks and limits

The builder rejects exact pixel matches and screens 64-bit perceptual hashes against the original validation and test splits (distance at most 8) and training (at most 5), including horizontal flips. It checks geometry, class IDs and overlapping labels. All 130 candidate phone crops and the other target crops from these two new sources were visually reviewed, plus samples from Kai and Sojib. The local exclude.txt removes 32 whole frames. Keep that file when rebuilding with src/mywork_yolo/build_expanded.py. Source archives are stored under dataset/balanced/sources.

Matching a phone to a body is a heuristic. Partial labels, same-room similarity and ambiguous poses remain possible. The validation set contains only nine standing boxes. Compare per-class precision, recall and AP against V3 on the same validation list. No accuracy gain has been measured yet.
