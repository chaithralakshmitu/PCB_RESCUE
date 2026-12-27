def calculate_evaluation_metrics(
    reference_count,
    detected_count,
    matched_count
):
    """Calculate component detection metrics from matching outcomes."""
    true_positive = max(0, min(matched_count, reference_count, detected_count))
    false_positive = max(0, detected_count - true_positive)
    false_negative = max(0, reference_count - true_positive)
    true_negative = 0

    predicted_positive = true_positive + false_positive
    actual_positive = true_positive + false_negative
    all_outcomes = predicted_positive + actual_positive - true_positive

    precision = (
        true_positive / predicted_positive
        if predicted_positive
        else 0.0
    )
    recall = (
        true_positive / actual_positive
        if actual_positive
        else 0.0
    )
    accuracy = (
        (true_positive + true_negative) / all_outcomes
        if all_outcomes
        else 0.0
    )
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "accuracy": accuracy,
        "false_discovery_rate": (
            false_positive / predicted_positive
            if predicted_positive
            else 0.0
        ),
        "false_negative_rate": (
            false_negative / actual_positive
            if actual_positive
            else 0.0
        )
    }
