# precision_recall_curve

sklearn.metrics.precision_recall_curve(*y_true*, *y_score*, *\**, *pos_label=None*, *sample_weight=None*, *drop_intermediate=False*)[source]
:   Compute precision-recall pairs for different probability thresholds.

    Note: Support beyond binary classification tasks, via one-vs-rest or
    one-vs-one, is not implemented.

    The precision is the ratio `tp / (tp + fp)` where `tp` is the number of
    true positives and `fp` the number of false positives. The precision is
    intuitively the ability of the classifier not to label as positive a sample
    that is negative.

    The recall is the ratio `tp / (tp + fn)` where `tp` is the number of
    true positives and `fn` the number of false negatives. The recall is
    intuitively the ability of the classifier to find all the positive samples.

    The last precision and recall values are 1. and 0. respectively and do not
    have a corresponding threshold. This ensures that the graph starts on the
    y axis.

    The first precision and recall values are precision=class balance and recall=1.0
    which corresponds to a classifier that always predicts the positive class.

    Read more in the User Guide.

    Parameters:
    :   **y_true**: array-like of shape (n_samples,)
        :   True binary labels. If labels are not either {-1, 1} or {0, 1}, then
            pos_label should be explicitly given.

        **y_score**: array-like of shape (n_samples,)
        :   Target scores, can either be probability estimates of the positive
            class, or non-thresholded measure of decisions (as returned by
            `decision_function` on some classifiers).
            For decision_function scores, values greater than or equal to
            zero should indicate the positive class.

        **pos_label**: int, float, bool or str, default=None
        :   The label of the positive class.
            When `pos_label=None`, if y_true is in {-1, 1} or {0, 1},
            `pos_label` is set to 1, otherwise an error will be raised.

        **sample_weight**: array-like of shape (n_samples,), default=None
        :   Sample weights.

        **drop_intermediate**: bool, default=False
        :   Whether to drop some suboptimal thresholds which would not appear
            on a plotted precision-recall curve. This is useful in order to create
            lighter precision-recall curves.

            Added in version 1.3.

    Returns:
    :   **precision**: ndarray of shape (n_thresholds + 1,)
        :   Precision values such that element i is the precision of
            predictions with score >= thresholds[i] and the last element is 1.

        **recall**: ndarray of shape (n_thresholds + 1,)
        :   Decreasing recall values such that element i is the recall of
            predictions with score >= thresholds[i] and the last element is 0.

        **thresholds**: ndarray of shape (n_thresholds,)
        :   Increasing thresholds on the decision function used to compute
            precision and recall where `n_thresholds = len(np.unique(y_score))`.

    See also

    `PrecisionRecallDisplay.from_estimator`
    :   Plot Precision Recall Curve given a binary classifier.

    `PrecisionRecallDisplay.from_predictions`
    :   Plot Precision Recall Curve using predictions from a binary classifier.

    `average_precision_score`
    :   Compute average precision from prediction scores.

    `det_curve`
    :   Compute error rates for different probability thresholds.

    `roc_curve`
    :   Compute Receiver operating characteristic (ROC) curve.

    `confusion_matrix_at_thresholds`
    :   For binary classification, compute true negative, false positive, false negative and true positive counts per threshold.

    Examples

    ```
    >>> import numpy as np
    >>> from sklearn.metrics import precision_recall_curve
    >>> y_true = np.array([0, 0, 1, 1])
    >>> y_scores = np.array([0.1, 0.4, 0.35, 0.8])
    >>> precision, recall, thresholds = precision_recall_curve(
    ...     y_true, y_scores)
    >>> precision
    array([0.5       , 0.66666667, 0.5       , 1.        , 1.        ])
    >>> recall
    array([1. , 1. , 0.5, 0.5, 0. ])
    >>> thresholds
    array([0.1 , 0.35, 0.4 , 0.8 ])
    ```