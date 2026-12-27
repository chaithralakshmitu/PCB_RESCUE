import cv2

reference = cv2.imread(
    "dataset/reference_test/reference.jpg"
)

aligned = cv2.imread(
    "dataset/reference_test/aligned.jpg"
)

# Resize both to the same dimensions
aligned = cv2.resize(
    aligned,
    (reference.shape[1], reference.shape[0])
)

# Blend both images
overlay = cv2.addWeighted(
    reference, 0.5,
    aligned, 0.5,
    0
)

cv2.imwrite(
    "dataset/reference_test/overlay.jpg",
    overlay
)

print("Overlay created successfully!")