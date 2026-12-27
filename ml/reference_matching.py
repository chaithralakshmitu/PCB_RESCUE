import cv2
import numpy as np

# Load images
reference = cv2.imread("dataset/reference_test/reference.jpg")
test = cv2.imread("dataset/reference_test/test.jpg")

# Convert to grayscale
gray1 = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)

# Create ORB detector
orb = cv2.ORB_create(nfeatures=1000)

# Detect keypoints and descriptors
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

print("Reference keypoints:", len(kp1))
print("Test keypoints:", len(kp2))

# Match features
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

matches = bf.knnMatch(des1, des2, k=2)

# Apply ratio test
good = []

for pair in matches:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)

print("Good matches:", len(good))

# Estimate transformation
if len(good) >= 4:

    src = np.float32(
        [kp2[m.trainIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    dst = np.float32(
        [kp1[m.queryIdx].pt for m in good]
    ).reshape(-1, 1, 2)

    matrix, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, 5.0
    )

    if matrix is not None:

        aligned = cv2.warpPerspective(
            test, matrix,
            (reference.shape[1], reference.shape[0])
        )

        cv2.imwrite(
            "dataset/reference_test/aligned.jpg",
            aligned
        )

        print("PCB alignment successful!")

    else:
        print("Could not estimate transformation.")

else:
    print("Not enough matches for alignment.")