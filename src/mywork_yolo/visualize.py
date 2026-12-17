from pathlib import Path
from collections import defaultdict
import random

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "dataset" / "balanced" / "max.yaml"
OUTPUT = ROOT / "results" / "annotations"

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(42)

COLORS = [
    (0, 255, 0),      # hand_raising
    (255, 180, 0),    # look_forward
    (255, 0, 255),    # reading
    (0, 0, 255),      # sleep
    (255, 255, 0),    # standing
    (0, 165, 255),    # turn_head
    (128, 0, 255),    # using_device
    (0, 255, 255),    # writing
]


def get_label_path(image_path):
    return (
        image_path.parent.parent
        / "labels"
        / f"{image_path.stem}.txt"
    )


def draw_annotations(image_path, names):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read {image_path}")

    height, width = image.shape[:2]

    label_path = get_label_path(image_path)

    for line in label_path.read_text().splitlines():

        class_id, x, y, w, h = map(float, line.split())

        class_id = int(class_id)

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        color = COLORS[class_id]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            image,
            names[class_id],
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return image


def main():

    with open(CONFIG, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    names = config["names"]

    train_file = Path(config["path"]) / config["train"]

    images = [
        Path(line.strip())
        for line in train_file.read_text().splitlines()
        if line.strip()
    ]

    images_by_class = defaultdict(list)

    print("Reading dataset...")

    for image_path in images:

        label_path = get_label_path(image_path)

        class_ids = {
            int(line.split()[0])
            for line in label_path.read_text().splitlines()
            if line.strip()
        }

        for class_id in class_ids:
            images_by_class[class_id].append(image_path)

    for class_id, name in enumerate(names):

        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)

        available = images_by_class[class_id]

        selected = random.sample(
            available,
            min(5, len(available))
        )

        for index, image_path in enumerate(selected):

            annotated = draw_annotations(image_path, names)

            output_path = folder / f"sample_{index + 1}.jpg"

            if not cv2.imwrite(str(output_path), annotated):
                raise OSError(f"Cannot save {output_path}")

        print(f"{name}: {len(selected)} samples saved")

    print("\nVisualization complete.")
    print(OUTPUT)


if __name__ == "__main__":
    main()