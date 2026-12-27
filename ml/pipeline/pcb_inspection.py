
import cv2
import json
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from pathlib import Path
from ultralytics import YOLO

try:
    from .evaluation_metrics import calculate_evaluation_metrics
except ImportError:
    from evaluation_metrics import calculate_evaluation_metrics


# ==========================================
# 1. FILE PATHS AND SETTINGS
# ==========================================

REFERENCE_PATH = "dataset/reference_test/reference.jpg"
TEST_PATH = "dataset/reference_test/displaced_test.jpg"

YOLO_PATH = "models/detection/pcb_rescue_best.pt"
GNN_PATH = "models/gnn/pcb_gnn_model.pth"
GRAPH_PATH = "dataset/reference_test/component_graph.pt"

OUTPUT_DIR = Path("results/inspection")
OUTPUT_IMAGE = OUTPUT_DIR / "inspection_result.jpg"
OUTPUT_JSON = OUTPUT_DIR / "inspection_report.json"

DISPLACEMENT_THRESHOLD = 0.03
MATCH_THRESHOLD = 0.12
GNN_VERIFICATION_THRESHOLD = 0.55
GNN_MAX_ERROR = 0.12
DETECTION_CONFIDENCE_THRESHOLD = 0.25

CLASS_NAMES = {
    0: "IC",
    1: "LED",
    2: "Capacitor",
    3: "Connector",
    4: "Diode",
    5: "Potentiometer",
    6: "Resistor",
    7: "Transistor"
}

# OpenCV uses BGR colour format
COLORS = {
    "NORMAL": (50, 200, 50),
    "POTENTIALLY DISPLACED": (40, 40, 230),
    "POSSIBLY MISSING": (0, 165, 255)
}


# ==========================================
# 2. GNN ARCHITECTURE
# ==========================================

class PCBGraphNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(13, 64)
        self.layer2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, 2)

    def forward(self, x, edge_index):

        h = F.relu(self.layer1(x))

        source = edge_index[0]
        target = edge_index[1]

        messages = torch.zeros_like(h)

        messages.index_add_(
            0, target, h[source]
        )

        degree = torch.zeros(h.size(0), 1)

        degree.index_add_(
            0,
            target,
            torch.ones(target.size(0), 1)
        )

        messages = messages / degree.clamp(min=1)

        h = torch.cat([h, messages], dim=1)

        h = F.relu(self.layer2(h))

        return torch.sigmoid(self.output(h))


def prepare_features(x):

    classes = F.one_hot(
        x[:, 0].long(),
        num_classes=8
    ).float()

    return torch.cat(
        [classes, x[:, 1:]],
        dim=1
    )


# ==========================================
# 3. ALIGN TEST IMAGE WITH REFERENCE
# ==========================================

def align_images(reference, test):

    gray1 = cv2.cvtColor(
        reference, cv2.COLOR_BGR2GRAY
    )

    gray2 = cv2.cvtColor(
        test, cv2.COLOR_BGR2GRAY
    )

    orb = cv2.ORB_create(nfeatures=1000)

    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    print("Reference keypoints:", len(kp1))
    print("Test keypoints:", len(kp2))

    if des1 is None or des2 is None:
        raise ValueError(
            "Could not extract image descriptors."
        )

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING
    )

    matches = matcher.knnMatch(
        des1, des2, k=2
    )

    good = []

    for pair in matches:

        if len(pair) == 2:

            m, n = pair

            if m.distance < 0.75 * n.distance:
                good.append(m)

    print("Good matches:", len(good))

    if len(good) < 4:
        raise ValueError(
            "Not enough matches for alignment."
        )

    src = np.float32([
        kp2[m.trainIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    dst = np.float32([
        kp1[m.queryIdx].pt for m in good
    ]).reshape(-1, 1, 2)

    matrix, mask = cv2.findHomography(
        src,
        dst,
        cv2.RANSAC,
        5.0
    )

    if matrix is None:
        raise ValueError(
            "Could not calculate homography."
        )

    aligned = cv2.warpPerspective(
        test,
        matrix,
        (reference.shape[1], reference.shape[0])
    )

    print("PCB alignment successful!")

    return aligned


# ==========================================
# 4. YOLO COMPONENT DETECTION
# ==========================================

def detect_components(model, image):

    result = model(
        image,
        conf=DETECTION_CONFIDENCE_THRESHOLD
    )[0]

    detections = []

    height, width = image.shape[:2]

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        crop = image[
            max(0, int(y1)):min(height, int(y2)),
            max(0, int(x1)):min(width, int(x2))
        ]

        feature = extract_visual_feature(crop)

        detections.append({

            "class_id": class_id,

            "confidence": confidence,

            "x": center_x / width,

            "y": center_y / height,

            "w": (x2 - x1) / width,

            "h": (y2 - y1) / height,

            "box": (
                int(x1),
                int(y1),
                int(x2),
                int(y2)
            ),

            "feature": feature
        })

    return detections


def extract_visual_feature(crop):

    if crop.size == 0:
        return np.zeros(1024, dtype=np.float32)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )
    feature = resized.astype(np.float32) / 255.0

    return feature.flatten()


def build_reference_features(reference_nodes, reference_detections):

    features = [None] * len(reference_nodes)

    for i, ref in enumerate(reference_nodes):

        candidates = []

        for detection in reference_detections:

            if int(ref[0]) != detection["class_id"]:
                continue

            distance = np.sqrt(
                (float(ref[1]) - detection["x"]) ** 2 +
                (float(ref[2]) - detection["y"]) ** 2
            )

            if distance <= MATCH_THRESHOLD:
                candidates.append(
                    (distance, detection["feature"])
                )

        if candidates:
            candidates.sort(key=lambda item: item[0])
            features[i] = candidates[0][1]

    return features


# ==========================================
# 5. MATCH REFERENCE AND TEST COMPONENTS
# ==========================================

def match_components(
    reference_nodes,
    detections,
    reference_features=None
):

    matched = {}

    used_detections = set()

    if len(reference_nodes) == 0 or len(detections) == 0:
        return matched, used_detections

    costs = np.full(
        (len(reference_nodes), len(detections)),
        1e6,
        dtype=np.float64
    )

    for i, ref in enumerate(reference_nodes):

        for j, det in enumerate(detections):

            if int(ref[0]) != det["class_id"]:
                continue

            distance = np.sqrt(

                (float(ref[1]) - det["x"]) ** 2 +

                (float(ref[2]) - det["y"]) ** 2

            )

            if distance <= MATCH_THRESHOLD:
                feature_cost = 0.0

                if (
                    reference_features is not None
                    and reference_features[i] is not None
                ):
                    feature_cost = float(np.linalg.norm(
                        reference_features[i] - det["feature"]
                    )) * 0.005

                costs[i, j] = (
                    distance
                    - (det["confidence"] * 0.01)
                    + feature_cost
                )

    reference_indexes, detection_indexes = linear_sum_assignment(costs)

    for i, j in zip(reference_indexes, detection_indexes):
        if costs[i, j] < MATCH_THRESHOLD:
            matched[int(i)] = int(j)
            used_detections.add(int(j))

    return matched, used_detections


# ==========================================
# 6. DRAW LABELS
# ==========================================

def draw_label(
    image,
    text,
    x,
    y,
    color,
    font_scale=0.42
):

    font = cv2.FONT_HERSHEY_SIMPLEX

    thickness = 1

    (text_w, text_h), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    image_h, image_w = image.shape[:2]

    x = max(
        2,
        min(x, image_w - text_w - 8)
    )

    y = max(
        text_h + 8,
        min(y, image_h - baseline - 3)
    )

    cv2.rectangle(
        image,
        (x, y - text_h - 7),
        (x + text_w + 7, y + baseline - 2),
        color,
        -1
    )

    cv2.putText(
        image,
        text,
        (x + 3, y - 3),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


def verify_estimates(report, detections):

    verified = 0
    manual_review = 0

    for item in report:

        estimate = item.get("gnn_estimated_position")
        observed = item.get("observed_position")

        if observed is None or estimate is None:
            item["verification_status"] = "MANUAL REVIEW"
            item["verification_confidence"] = 0.0
            item["verification_reason"] = (
                "No reliable test detection was matched."
            )
            manual_review += 1
            continue

        detection_index = item.get("detection_index")
        detection_confidence = (
            detections[detection_index]["confidence"]
            if detection_index is not None
            else 0.0
        )

        gnn_error = float(np.sqrt(
            (estimate[0] - observed[0]) ** 2 +
            (estimate[1] - observed[1]) ** 2
        ))
        agreement = max(
            0.0,
            1.0 - (gnn_error / GNN_MAX_ERROR)
        )
        confidence = (
            (0.65 * detection_confidence)
            + (0.35 * agreement)
        )

        item["verification_confidence"] = float(confidence)

        if confidence >= GNN_VERIFICATION_THRESHOLD:
            item["verification_status"] = "VERIFIED"
            item["verification_reason"] = (
                "Detection and GNN position estimates agree."
            )
            verified += 1
        else:
            item["verification_status"] = "MANUAL REVIEW"
            item["verification_reason"] = (
                "Detection or GNN position agreement is below threshold."
            )
            manual_review += 1

    return verified, manual_review


def evaluate_pipeline(report, detections):

    matched_items = [
        item for item in report
        if item["observed_position"] is not None
    ]

    displacements = [
        item["displacement"]
        for item in matched_items
        if item["displacement"] is not None
    ]

    gnn_errors = []

    for item in matched_items:
        estimate = item.get("gnn_estimated_position")
        observed = item.get("observed_position")

        if estimate is not None and observed is not None:
            gnn_errors.append(
                float(np.sqrt(
                    (estimate[0] - observed[0]) ** 2 +
                    (estimate[1] - observed[1]) ** 2
                ))
            )

    reference_count = len(report)
    matched_count = len(matched_items)

    verified, manual_review = verify_estimates(
        report,
        detections
    )

    evaluation_metrics = calculate_evaluation_metrics(
        reference_count,
        len(detections),
        matched_count
    )

    return {
        "reference_components": reference_count,
        "detected_components": len(detections),
        "matched_components": matched_count,
        "match_rate": (
            matched_count / reference_count
            if reference_count
            else 0.0
        ),
        "mean_displacement": (
            float(np.mean(displacements))
            if displacements
            else 0.0
        ),
        "gnn_mean_error": (
            float(np.mean(gnn_errors))
            if gnn_errors
            else 0.0
        ),
        "verified_components": verified,
        "manual_review_components": manual_review,
        "verification_rate": (
            verified / reference_count
            if reference_count
            else 0.0
        ),
        **evaluation_metrics
    }


# ==========================================
# 7. CLEAN INSPECTION VISUALIZATION
# ==========================================

def annotate_inspection(image, report, detections):

    pcb = image.copy()

    image_h, image_w = pcb.shape[:2]

    # Draw component boxes and markers
    for item in report:

        status = item["status"]

        color = COLORS[status]

        component_number = item["component"]

        if item["observed_position"] is not None:

            detection_index = item["detection_index"]

            x1, y1, x2, y2 = detections[detection_index]["box"]

            # Normal components: thin green boxes
            if status == "NORMAL":

                cv2.rectangle(
                    pcb,
                    (x1, y1),
                    (x2, y2),
                    color,
                    1
                )

            # Displaced components: red box and label
            elif status == "POTENTIALLY DISPLACED":

                cv2.rectangle(
                    pcb,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3
                )

                class_name = CLASS_NAMES.get(
                    item["class_id"],
                    "Unknown"
                )

                label = (
                    f"#{component_number} "
                    f"{class_name} DISPLACED"
                )

                draw_label(
                    pcb,
                    label,
                    x1,
                    max(22, y1 - 6),
                    color,
                    font_scale=0.48
                )

        else:

            # Mark expected position of unmatched reference node
            px = int(
                item["reference_position"][0] * image_w
            )

            py = int(
                item["reference_position"][1] * image_h
            )

            cv2.circle(
                pcb,
                (px, py),
                11,
                color,
                2
            )

            cv2.drawMarker(
                pcb,
                (px, py),
                color,
                markerType=cv2.MARKER_CROSS,
                markerSize=18,
                thickness=2
            )

            class_name = CLASS_NAMES.get(
                item["class_id"],
                "Unknown"
            )

            label = (
                f"#{component_number} "
                f"{class_name} CHECK"
            )

            draw_label(
                pcb,
                label,
                px + 13,
                max(22, py - 8),
                color,
                font_scale=0.45
            )

    # Calculate summary
    normal = sum(
        x["status"] == "NORMAL"
        for x in report
    )

    displaced = sum(
        x["status"] == "POTENTIALLY DISPLACED"
        for x in report
    )

    missing = sum(
        x["status"] == "POSSIBLY MISSING"
        for x in report
    )

    # Create separate summary panel
    panel_width = 300

    panel = np.full(
        (image_h, panel_width, 3),
        (35, 35, 35),
        dtype=np.uint8
    )

    left = 22

    y = 48

    cv2.putText(
        panel,
        "PCB-RESCUE",
        (left, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    y += 35

    cv2.putText(
        panel,
        "INSPECTION SUMMARY",
        (left, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 210, 210),
        1,
        cv2.LINE_AA
    )

    y += 45

    summary = [

        (
            f"Reference components: {len(report)}",
            (235, 235, 235)
        ),

        (
            f"Normal: {normal}",
            COLORS["NORMAL"]
        ),

        (
            f"Displaced: {displaced}",
            COLORS["POTENTIALLY DISPLACED"]
        ),

        (
            f"Possibly missing: {missing}",
            COLORS["POSSIBLY MISSING"]
        )
    ]

    for text, color in summary:

        cv2.putText(
            panel,
            text,
            (left, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA
        )

        y += 34

    # Colour legend
    y += 28

    cv2.putText(
        panel,
        "LEGEND",
        (left, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    y += 28

    legend = [

        (
            "Normal component",
            COLORS["NORMAL"]
        ),

        (
            "Potentially displaced",
            COLORS["POTENTIALLY DISPLACED"]
        ),

        (
            "Needs visual check",
            COLORS["POSSIBLY MISSING"]
        )
    ]

    for text, color in legend:

        cv2.rectangle(
            panel,
            (left, y - 11),
            (left + 16, y + 5),
            color,
            -1
        )

        cv2.putText(
            panel,
            text,
            (left + 27, y + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (235, 235, 235),
            1,
            cv2.LINE_AA
        )

        y += 32

    # Combine PCB and summary side by side
    final_image = np.hstack(
        (pcb, panel)
    )

    return final_image


# ==========================================
# 8. MAIN INSPECTION PIPELINE
# ==========================================

def main(reference_path=REFERENCE_PATH, test_path=TEST_PATH):

    print("\nStarting PCB-Rescue inspection...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load images
    reference = cv2.imread(str(reference_path))

    test = cv2.imread(str(test_path))

    if reference is None or test is None:

        raise FileNotFoundError(
            "Could not load reference or test PCB image."
        )

    # Align images
    aligned = align_images(
        reference,
        test
    )

    # Load YOLO model
    yolo = YOLO(YOLO_PATH)

    # Detect test components
    detections = detect_components(
        yolo,
        aligned
    )

    print(
        "Test components detected:",
        len(detections)
    )

    # Load reference graph
    graph = torch.load(
        GRAPH_PATH,
        map_location="cpu",
        weights_only=True
    )

    reference_nodes = graph["x"]

    edge_index = graph["edge_index"]

    reference_detections = detect_components(
        yolo,
        reference
    )

    reference_features = build_reference_features(
        reference_nodes.numpy(),
        reference_detections
    )

    # Match components
    matched, used = match_components(
        reference_nodes.numpy(),
        detections,
        reference_features
    )

    print(
        "Matched components:",
        len(matched)
    )

    print(
        "Unmatched reference components:",
        len(reference_nodes) - len(matched)
    )

    print(
        "Unmatched test detections:",
        len(detections) - len(used)
    )

    # Prepare GNN input
    gnn_input = reference_nodes.clone()

    report = []

    # Compare reference and observed positions
    for i in range(len(reference_nodes)):

        ref = reference_nodes[i]

        class_id = int(ref[0])

        expected_x = float(ref[1])

        expected_y = float(ref[2])

        if i in matched:

            detection_index = matched[i]

            det = detections[detection_index]

            observed_x = det["x"]

            observed_y = det["y"]

            gnn_input[i, 1] = observed_x

            gnn_input[i, 2] = observed_y

            gnn_input[i, 3] = det["w"]

            gnn_input[i, 4] = det["h"]

            gnn_input[i, 5] = det["confidence"]

            distance = float(np.sqrt(

                (observed_x - expected_x) ** 2 +

                (observed_y - expected_y) ** 2

            ))

            if distance > DISPLACEMENT_THRESHOLD:

                status = "POTENTIALLY DISPLACED"

            else:

                status = "NORMAL"

            report.append({

                "component": i + 1,

                "class_id": class_id,

                "class_name": CLASS_NAMES.get(
                    class_id,
                    "Unknown"
                ),

                "status": status,

                "observed_position": [
                    float(observed_x),
                    float(observed_y)
                ],

                "reference_position": [
                    expected_x,
                    expected_y
                ],

                "displacement": distance,

                "detection_index": detection_index
            })

        else:

            # No matching detection found.
            # This does not prove physical absence.

            gnn_input[i, 5] = 0.0

            report.append({

                "component": i + 1,

                "class_id": class_id,

                "class_name": CLASS_NAMES.get(
                    class_id,
                    "Unknown"
                ),

                "status": "POSSIBLY MISSING",

                "reference_position": [
                    expected_x,
                    expected_y
                ],

                "observed_position": None,

                "displacement": None,

                "detection_index": None
            })

    # Load trained GNN
    gnn = PCBGraphNetwork()

    gnn.load_state_dict(
        torch.load(
            GNN_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    gnn.eval()

    # Generate experimental position estimates
    with torch.no_grad():

        predictions = gnn(
            prepare_features(gnn_input),
            edge_index
        )

    for item in report:

        index = item["component"] - 1

        if item["observed_position"] is not None:

            item["gnn_estimated_position"] = [

                float(predictions[index, 0]),

                float(predictions[index, 1])

            ]

    # Create clean annotated image
    annotated = annotate_inspection(
        aligned,
        report,
        detections
    )

    # Save annotated image
    if not cv2.imwrite(
        str(OUTPUT_IMAGE),
        annotated
    ):

        raise IOError(
            "Could not save inspection image."
        )

    metrics = evaluate_pipeline(
        report,
        detections
    )

    # Remove internal drawing index from JSON
    clean_report = []

    for item in report:

        clean_item = {
            key: value
            for key, value in item.items()
            if key != "detection_index"
        }

        clean_report.append(clean_item)

    # Save JSON report
    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            clean_report,
            file,
            indent=4
        )

    # Final summary
    normal = sum(
        item["status"] == "NORMAL"
        for item in report
    )

    displaced = sum(
        item["status"] == "POTENTIALLY DISPLACED"
        for item in report
    )

    missing = sum(
        item["status"] == "POSSIBLY MISSING"
        for item in report
    )

    print("\nPCB INSPECTION SUMMARY")

    print("----------------------")

    print("Normal components:", normal)

    print("Potentially displaced:", displaced)

    print("Possibly missing:", missing)

    print("\nInspection image:", OUTPUT_IMAGE)

    print("Inspection report:", OUTPUT_JSON)
    return {
        "report": clean_report,
        "inspection_image": str(OUTPUT_IMAGE),
        "inspection_report": str(OUTPUT_JSON),
        "pipeline_metrics": metrics
    }


# ==========================================
# 9. RUN PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
