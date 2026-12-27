from pathlib import Path

dataset = Path("dataset/processed/pcb_detection")

for split in ["train", "valid", "test"]:
    image_folder = dataset / split / "images"
    label_folder = dataset / split / "labels"

    images = list(image_folder.iterdir())
    labels = list(label_folder.glob("*.txt"))

    invalid = 0

    for file in labels:
        for line in file.read_text().splitlines():
            values = line.split()

            if len(values) != 5:
                invalid += 1
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])

                if not (0 <= class_id < 8):
                    invalid += 1

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    invalid += 1

                if w <= 0 or h <= 0:
                    invalid += 1

            except ValueError:
                invalid += 1

    print("\n", split.upper())
    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Invalid annotations:", invalid)