import cv2
from pathlib import Path

# Find an existing PCB image
folder = Path("dataset/processed/pcb_detection/train/images")
images = sorted(folder.glob("*"))

if not images:
    print("No PCB images found!")
    exit()

# Read the first image
image = cv2.imread(str(images[0]))

if image is None:
    print("Could not read image!")
    exit()

height, width = image.shape[:2]

# Save original as reference
cv2.imwrite("dataset/reference_test/reference.jpg", image)

# Create a slightly rotated and shifted test image
matrix = cv2.getRotationMatrix2D(
    (width // 2, height // 2), 5, 1.0
)

matrix[0, 2] += 15
matrix[1, 2] += 10

test_image = cv2.warpAffine(
    image, matrix, (width, height)
)

cv2.imwrite(
    "dataset/reference_test/test.jpg",
    test_image
)

print("Reference and test images created!")
print("Reference:", image.shape)
print("Test:", test_image.shape)