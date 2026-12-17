# TarkiZ classroom dataset guide

Use [dataset/balanced/max.yaml](../dataset/balanced/max.yaml) for the eight-class experiment. It selects **2,300 labeled boxes per class**. One image can contain several students, several classes, or multiple boxes of the same class. Each training image appears once.

| Split | Image list relative to `dataset/balanced/` | Images | Boxes |
|---|---|---:|---:|
| Training | `max_train.txt` | 5,911 | 18,400 |
| Validation | `valid.txt` | 851 | 4,883 |
| Test | `test.txt` | 915 | 5,439 |

The validation and test lists retain their natural class frequencies. Use validation to select a model and reserve test for final evaluation. [Per-class counts](../dataset/balanced/max_counts.json) include all three splits.

**Choose the YAML carefully.** `dataset/balanced/data.yaml` and `unique.yaml` select the smaller 2,000-box experiment. `dataset/data.yaml` describes the original nine-class pool. Scanning the whole `train/images` folder would include excluded examples and miss the additional sources.

## Follow one example from YAML to a box

1. Open `max.yaml`. Its `path` points to the local `dataset` directory. Resolve `train: balanced/max_train.txt` against that directory. The same rule applies to `val` and `test`.
2. Read the split list. Each line is an absolute path to one image. The first image in this build ends in `balanced/extra/images/sojib_b8def2b2c5f5a17801af.jpg`.
3. Replace the `images` directory with `labels` and change the extension to `.txt`. The matching file is `balanced/extra/labels/sojib_b8def2b2c5f5a17801af.txt`. The same convention pairs `train/images` with `train/labels` for the original images.
4. Read one row per box. The first integer indexes the zero-based `names` array in `max.yaml`. The other four values are the center X, center Y, width and height as fractions of the saved image's width or height. The origin is the upper left. Ground-truth rows have no confidence score.

~~~text
0 0.16828646 0.63061581 0.33657292 0.73876838
3 0.55551562 0.83557904 0.35663021 0.32884191
3 0.85578646 0.75683824 0.28842708 0.36621324
~~~

This image has one `hand_raising` box and two `sleep` boxes. In the original Sojib annotation, the second row starts with `2` for `sleep`. The merger changes that ID to `3` because the shared ID `2` means `reading`. Here the box geometry is unchanged apart from rounding.

To draw a box on an image of width `W` and height `H`, compute the pixel corners as follows.

~~~text
left   = (x_center - width / 2) * W
right  = (x_center + width / 2) * W
top    = (y_center - height / 2) * H
bottom = (y_center + height / 2) * H
~~~

### Inspect a training example in PowerShell

Run from the `mywork-YOLO` root. Change `$index` to browse other images. These commands only read files.

~~~powershell
$index = 0
$paths = Get-Content -LiteralPath .\dataset\balanced\max_train.txt
$image = [System.IO.FileInfo]::new($paths[$index])
$label = Join-Path $image.Directory.Parent.FullName ("labels\" + $image.BaseName + ".txt")
$image.FullName
$label
Get-Content -LiteralPath $label
Import-Csv .\dataset\balanced\max_selection.csv |
    Where-Object { [System.IO.Path]::GetFileName($_.image) -eq $image.Name } |
    Format-List source, original, image, tile_xyxy, appearances
~~~

For `kaggle1`, `kaggle2` and `scb5`, look up the returned `original` ID in `dataset/manifest.csv` under `id` to find the original ZIP member names. For the other five sources, `original` already identifies the image inside the archive. `tile_xyxy` records the pixel crop boundaries or `null` for a full frame.

## How the labels merge

The merger translates **(source, original ID)** into a shared ID. Source IDs are local to their archive. For example, original ID 0 means raising a hand in Kaggle 1, facing forward in Kaggle 2 and using a phone in Mywork. A class name is a display label. The first column in every annotation must match its position in the shared list.

The cells below show the original ID and label mapped into each final class. A dash means no mapping from that source. The Kai labels are English descriptions from the [8,884-image class guide](https://www.jiangdabai.com/download/student_course_behavior).

| Final ID | Shared class | Kaggle 1 | Kaggle 2 | SCB5 | Mywork | SCD | Sojib | Kai | Bow |
|---:|---|---|---|---|---|---|---|---|---|
| 0 | `hand_raising` | 0 handrise | 1 举手 | 0 hand-raising | 4 hand-raising | — | 0 hand | 4 raising hands | — |
| 1 | `look_forward` | 1 look_forward | 0 看前方 | — | — | — | — | 2 looking up to listen | — |
| 2 | `reading` | 2 read | 2 阅读 | 1 read | 7 reading | — | 1 read | 1 looking at book | — |
| 3 | `sleep` | 3 sleep | 3 睡觉 | — | 8 sleep | 2 Sleeping | 2 sleep | — | — |
| 4 | `standing` | 4 stand | — | — | — | — | — | 5 standing | — |
| 5 | `turn_head` | 5 turn_head | — | — | 9 turn_head | — | — | 3 turning head | 1 TurnHead |
| 6 | `using_device` | 6 using_device | — | — | 0 Using_phone | 4 UOP | — | — | — |
| 7 | `writing` | 7 write | — | 2 write | 11 writing | — | 3 write | 0 writing with head down | — |

### Distinctions and exclusions

- **Head versus body.** `turn_head` stays as ID 5. Kaggle 2 ID 4, `转身`, means turning the body. It became ID 8 (`turn_around`) in the original pool. Its images are excluded from all active lists. IDs 0–7 keep their original ordering. No samples are repeated to compensate.
- **Posture versus attention.** Looking forward describes a visible direction. Mywork `upright` (10), `raise_head` (6), `bend` (1) and `bow_head` (3), and Bow `BowHead` (0), do not determine the direction of attention. They are omitted. There is no neutral, focused or distracted class.
- **Action versus object.** A phone or book in view alone does not establish interaction. Mywork `phone` (5) and `book` (2) are omitted. SCD `UOP` is interpreted as phone interaction based on a visual spot check. The `using_device` class includes phone interaction and broader device use. Some boxes cover hands and a phone, others cover a person's upper body.
- **Resting versus looking down.** `sleep` preserves the source posture label. A lowered head alone is insufficient. The data has no dedicated head-on-desk class and cannot establish that a person is asleep.
- **Other activities.** SCD Eating (0), Fighting (1), Talking (3), Kai group discussions (6) and teacher guidance (7) are outside the eight classes. Their rows are skipped. An image can remain if it has other eligible boxes.

## Source archives and actual contributions

The first three ZIPs live in `dataset/sources/`. The remaining five live in `dataset/balanced/sources/`. Counts below refer to the 2,300-box configuration only. The eight numeric columns are **final class IDs** from the table above. A zero can occur even when a mapping exists because selection only uses a subset of the pool.

| Source and archive | Images | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Kaggle 1 · mustafaxgm](https://www.kaggle.com/datasets/mustafaxgm/classroom-student-engagement-dataset) · `kaggle1.zip` | 31 | 3 | 96 | 50 | 15 | 34 | 94 | 41 | 28 |
| [Kaggle 2 · cubeai](https://www.kaggle.com/datasets/cubeai/student-behavior-detection-for-yolov8) · `kaggle2.zip` | 954 | 397 | 0 | 215 | 342 | 0 | 0 | 0 | 0 |
| [SCB5 · wintonYF](https://huggingface.co/datasets/wintonYF/SCB-Dataset/tree/main/SCB5-Handrise-Read-write-2024-9-17) · `scb5.zip` | 1,404 | 1,051 | 0 | 488 | 0 | 0 | 0 | 0 | 1,988 |
| [Mywork V6 mirror](https://www.kaggle.com/datasets/sudekaygisiz/student-behaviour-detection-neazg) · `mywork.zip` | 214 | 0 | 0 | 215 | 121 | 0 | 395 | 2,070 | 0 |
| [SCD · joyrajbongshi](https://www.kaggle.com/datasets/joyrajbongshi/student-classroom-behavior-yolov9-model-dataset) · `scd.zip` | 130 | 0 | 0 | 0 | 243 | 0 | 0 | 189 | 0 |
| [Sojib · mdsojibsheikh75](https://www.kaggle.com/datasets/mdsojibsheikh75/classroom-student-behavior) · `sojib.zip` | 1,308 | 742 | 0 | 7 | 1,579 | 0 | 0 | 0 | 99 |
| [Kai · kaiyueyyds](https://www.kaggle.com/datasets/kaiyueyyds/dataset-of-student-classroom-behavior) · `kai.zip` | 1,220 | 107 | 2,204 | 1,325 | 0 | 2,266 | 61 | 0 | 185 |
| [Bow · wintonYF](https://huggingface.co/datasets/wintonYF/SCB-Dataset/tree/main/SCB_BowTurnHead_20250509) · `bow.zip` | 650 | 0 | 0 | 0 | 0 | 0 | 1,750 | 0 | 0 |
| **Total** | **5,911** | **2,300** | **2,300** | **2,300** | **2,300** | **2,300** | **2,300** | **2,300** | **2,300** |

## How the training list is built

1. [build_dataset.py](../dataset/build_dataset.py) maps the first three datasets, clips boxes to image bounds, removes invalid boxes and duplicates, then groups related filenames for splitting. The group rules are heuristics. They cannot guarantee that each room or person appears in only one split.
2. [screen_pool.py](../dataset/balanced/screen_pool.py) adds training candidates from five other sources. A Kai frame must contain standing, SCD must contain sleep or device use, Mywork must contain device use, sleep or a head turn, Sojib must contain sleep, and Bow must contain a head turn. Other mapped boxes in qualifying frames stay eligible. Screening uses filenames, pixel hashes and perceptual similarity checks against held-out images.
3. [maximize.py](../dataset/balanced/maximize.py) excludes ID 8 and uses the [tile routine](../dataset/balanced/select_balanced.py) for crowded Kai scenes. The chosen split contains 1,172 standing-centered crops. A neighboring box must retain at least 35% of its area and measure at least four pixels on both axes after clipping. Coordinates are recalculated relative to the crop. These crops already exist on disk even when training-time augmentation is disabled.
4. The optimizer selects whole candidates to maximize the common class count, then favors more images at that count. Each image contributes all its retained boxes. [materialize.py](../dataset/balanced/materialize.py) writes the new image-label pairs and lists, reusing existing paths for the original sources.
5. [verify.py](../dataset/balanced/verify.py) checks path uniqueness, image decoding, duplicate RGB content, label bounds, class IDs, split membership and totals. Run `uv run python dataset/balanced/verify.py` from the project root to refresh the count reports. See the [build instructions](../dataset/balanced/README.md) if moving the dataset. The YAML root and absolute list paths must agree.

**Interpret results by source.** Mywork supplies 90% of device-use boxes. Kai supplies 2,266 of 2,300 standing boxes. Only nine standing boxes occur in validation and six in test. Review predictions on new classroom scenes before drawing conclusions from those scores. Some sources annotate only a subset of activities, so an unlabeled activity may still be present.

**Local files and reuse.** The ZIPs, classroom images, path lists and manifests are local and ignored by Git. A fresh checkout alone will not contain them. Kaggle 1 lists noncommercial terms, and [SCB restricts commercial use](https://github.com/Whiffe/SCB-dataset). Some other source licenses are unclear. Check source permissions before sharing data or deploying commercially.

