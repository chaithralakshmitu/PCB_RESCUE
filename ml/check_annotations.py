
from pathlib import Path
from collections import Counter

dataset = Path("dataset/raw/pcb-board-component.v1i.yolov8")

for split in ["train", "valid", "test"]:
    label_folder = dataset / split / "labels"
    image_folder = dataset / split / "images"

    labels = list(label_folder.glob("*.txt"))
    images = list(image_folder.iterdir())

    classes = Counter()
    invalid = 0

    for file in labels:
        for line in file.read_text().splitlines():
            values = line.split()

            if len(values) != 5:
                invalid += 1
                continue

            try:
                class_id = int(values[0])
                coords = list(map(float, values[1:]))

                if class_id not in range(8):
                    invalid += 1
                elif not all(0 <= x <= 1 for x in coords):
                    invalid += 1
                else:
                    classes[class_id] += 1
            except ValueError:
                invalid += 1

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Objects:", sum(classes.values()))
    print("Invalid annotations:", invalid)
    print("Class distribution:", dict(classes))
