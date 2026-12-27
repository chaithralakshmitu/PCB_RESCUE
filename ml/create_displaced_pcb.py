
import cv2
import numpy as np

# Load original reference image
image = cv2.imread(
    "dataset/reference_test/reference.jpg"
)

if image is None:
    print("Reference image not found!")
    exit()

# Select one component using your mouse
print("Select ONE component and press ENTER.")
roi = cv2.selectROI(
    "Select PCB Component",
    image,
    showCrosshair=True,
    fromCenter=False
)

cv2.destroyAllWindows()

x, y, w, h = map(int, roi)
print("Selected component size:", w, "x", h)
print("Selected component class will be checked using YOLO.")

if w == 0 or h == 0:
    print("No component selected!")
    exit()

# Extract selected component
component = image[y:y+h, x:x+w].copy()

# Create a mask for the selected region
mask = np.zeros(image.shape[:2], dtype=np.uint8)
mask[y:y+h, x:x+w] = 255

# Remove original component area using inpainting
clean_image = cv2.inpaint(
    image,
    mask,
    5,
    cv2.INPAINT_TELEA
)

# Move component to a new position
new_x = min(x + 40, image.shape[1] - w)
new_y = min(y + 25, image.shape[0] - h)

# Create component mask
component_mask = 255 * np.ones(
    component.shape[:2],
    dtype=np.uint8
)

# Paste component at new location
center = (
    new_x + w // 2,
    new_y + h // 2
)

displaced_image = cv2.seamlessClone(
    component,
    clean_image,
    component_mask,
    center,
    cv2.NORMAL_CLONE
)

# Save synthetic test image
cv2.imwrite(
    "dataset/reference_test/displaced_test.jpg",
    displaced_image
)

print("\nSynthetic displacement created!")
print("Original position:", (x, y))
print("New position:", (new_x, new_y))
print("Displacement:", (new_x-x, new_y-y), "pixels")
