
from pathlib import Path

dataset = Path("dataset/raw/pcb-board-component.v1i.yolov8")

for split in ["train", "valid", "test"]:
    folder = dataset / split / "labels"
    errors = []

    for file in folder.glob("*.txt"):
        for line_no, line in enumerate(
            file.read_text().splitlines(), start=1
        ):
            values = line.split()
            reason = ""

            if len(values) != 5:
                reason = "Wrong number of values"
            else:
                try:
                    class_id = int(values[0])
                    x, y, w, h = map(float, values[1:])

                    if class_id not in range(8):
                        reason = "Invalid class ID"
                    elif not all(0 <= v <= 1 for v in [x, y, w, h]):
                        reason = "Coordinate outside 0-1"
                    elif w <= 0 or h <= 0:
                        reason = "Zero or negative box size"

                except ValueError:
                    reason = "Non-numeric value"

            if reason:
                errors.append((file.name, line_no, reason, line))

    print(f"\n{split.upper()} - {len(errors)} errors")

    for item in errors[:10]:
        print(item)

