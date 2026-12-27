
from pathlib import Path
import shutil

source = Path("dataset/raw/pcb-board-component.v1i.yolov8")
target = Path("dataset/processed/pcb_detection")

for split in ["train", "valid", "test"]:

    image_source = source / split / "images"
    label_source = source / split / "labels"

    image_target = target / split / "images"
    label_target = target / split / "labels"

    image_target.mkdir(parents=True, exist_ok=True)
    label_target.mkdir(parents=True, exist_ok=True)

    # Copy images without changing them
    for image in image_source.iterdir():
        if image.is_file():
            shutil.copy2(image, image_target / image.name)

    converted = 0
    skipped = 0

    for file in label_source.glob("*.txt"):
        output_lines = []

        for line in file.read_text().splitlines():
            values = line.split()

            try:
                class_id = int(values[0])
                coords = list(map(float, values[1:]))

                if class_id not in range(8):
                    skipped += 1
                    continue

                # Existing bounding box
                if len(coords) == 4:
                    x, y, w, h = coords

                # Polygon with x,y coordinate pairs
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    xs = coords[0::2]
                    ys = coords[1::2]

                    if not all(0 <= v <= 1 for v in coords):
                        skipped += 1
                        continue

                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)

                    x = (x1 + x2) / 2
                    y = (y1 + y2) / 2
                    w = x2 - x1
                    h = y2 - y1

                else:
                    skipped += 1
                    continue

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    skipped += 1
                    continue

                if w <= 0 or h <= 0:
                    skipped += 1
                    continue

                output_lines.append(
                    f"{class_id} {x} {y} {w} {h}"
                )
                converted += 1

            except (ValueError, IndexError):
                skipped += 1

        output_file = label_target / file.name
        output_file.write_text("\n".join(output_lines))

    print(f"\n{split.upper()}")
    print("Converted objects:", converted)
    print("Skipped annotations:", skipped)
    print("Images copied:", len(list(image_target.iterdir())))
