## 3.4.4. Classification metrics

The `sklearn.metrics` module implements several loss, score, and utility functions
to measure classification performance. Some metrics might require probability estimates
of the positive class or non-thresholded decision values (as returned by
decision_function on some classifiers). Most implementations allow each sample
to provide a weighted contribution to the overall score, through the `sample_weight`
parameter.

Some of these are restricted to the binary classification case:

|  |  |
| --- | --- |
| `precision_recall_curve`(y_true, y_score, \*[, ...]) | Compute precision-recall pairs for different probability thresholds. |
| `roc_curve`(y_true, y_score, \*[, pos_label, ...]) | Compute Receiver operating characteristic (ROC). |
| `class_likelihood_ratios`(y_true, y_pred, \*[, ...]) | Compute binary classification positive and negative likelihood ratios. |
| `det_curve`(y_true, y_score[, pos_label, ...]) | Compute Detection Error Tradeoff (DET) for different probability thresholds. |
| `confusion_matrix_at_thresholds`(y_true, ...) | Calculate binary confusion matrix terms per classification threshold. |

Others also work in the multiclass case:

|  |  |
| --- | --- |
| `balanced_accuracy_score`(y_true, y_pred, \*[, ...]) | Compute the balanced accuracy. |
| `cohen_kappa_score`(y1, y2, \*[, labels, ...]) | Compute Cohen's kappa: a statistic that measures inter-annotator agreement. |
| `confusion_matrix`(y_true, y_pred, \*[, ...]) | Compute confusion matrix to evaluate the accuracy of a classification. |
| `hinge_loss`(y_true, pred_decision, \*[, ...]) | Average hinge loss (non-regularized). |
| `matthews_corrcoef`(y_true, y_pred, \*[, ...]) | Compute the Matthews correlation coefficient (MCC). |
| `roc_auc_score`(y_true, y_score, \*[, average, ...]) | Compute Area Under the Receiver Operating Characteristic Curve (ROC AUC) from prediction scores. |
| `top_k_accuracy_score`(y_true, y_score, \*[, ...]) | Top-k Accuracy classification score. |

Some also work in the multilabel case:

|  |  |
| --- | --- |
| `accuracy_score`(y_true, y_pred, \*[, ...]) | Accuracy classification score. |
| `classification_report`(y_true, y_pred, \*[, ...]) | Build a text report showing the main classification metrics. |
| `f1_score`(y_true, y_pred, \*[, labels, ...]) | Compute the F1 score, also known as balanced F-score or F-measure. |
| `fbeta_score`(y_true, y_pred, \*, beta[, ...]) | Compute the F-beta score. |
| `hamming_loss`(y_true, y_pred, \*[, sample_weight]) | Compute the average Hamming loss. |
| `jaccard_score`(y_true, y_pred, \*[, labels, ...]) | Jaccard similarity coefficient score. |
| `log_loss`(y_true[, y_proba, normalize, ...]) | Log loss, aka logistic loss or cross-entropy loss. |
| `multilabel_confusion_matrix`(y_true, y_pred, \*) | Compute a confusion matrix for each class or sample. |
| `precision_recall_fscore_support`(y_true, ...) | Compute precision, recall, F-measure and support for each class. |
| `precision_score`(y_true, y_pred, \*[, labels, ...]) | Compute the precision. |
| `recall_score`(y_true, y_pred, \*[, labels, ...]) | Compute the recall. |
| `roc_auc_score`(y_true, y_score, \*[, average, ...]) | Compute Area Under the Receiver Operating Characteristic Curve (ROC AUC) from prediction scores. |
| `zero_one_loss`(y_true, y_pred, \*[, ...]) | Zero-one classification loss. |
| `d2_log_loss_score`(y_true[, y_proba, ...]) | \(D^2\) score function, fraction of log loss explained. |

And some work with binary and multilabel (but not multiclass) problems:

|  |  |
| --- | --- |
| `average_precision_score`(y_true, y_score, \*) | Compute average precision (AP) from prediction scores. |

In the following sub-sections, we will describe each of those functions,
preceded by some notes on common API and metric definition.

### 3.4.4.1. From binary to multiclass and multilabel

Some metrics are essentially defined for binary classification tasks (e.g.
`f1_score`, `roc_auc_score`). In these cases, by default
only the positive label is evaluated, assuming by default that the positive
class is labelled `1` (though this may be configurable through the
`pos_label` parameter).

In extending a binary metric to multiclass or multilabel problems, the data
is treated as a collection of binary problems, one for each class.
There are then a number of ways to average binary metric calculations across
the set of classes, each of which may be useful in some scenario.
Where available, you should select among these using the `average` parameter.

* `"macro"` simply calculates the mean of the binary metrics,
  giving equal weight to each class. In problems where infrequent classes
  are nonetheless important, macro-averaging may be a means of highlighting
  their performance. On the other hand, the assumption that all classes are
  equally important is often untrue, such that macro-averaging will
  over-emphasize the typically low performance on an infrequent class.
* `"weighted"` accounts for class imbalance by computing the average of
  binary metrics in which each class’s score is weighted by its presence in the
  true data sample.
* `"micro"` gives each sample-class pair an equal contribution to the overall
  metric (except as a result of sample-weight). Rather than summing the
  metric per class, this sums the dividends and divisors that make up the
  per-class metrics to calculate an overall quotient.
  Micro-averaging may be preferred in multilabel settings, including
  multiclass classification where a majority class is to be ignored.
* `"samples"` applies only to multilabel problems. It does not calculate a
  per-class measure, instead calculating the metric over the true and predicted
  classes for each sample in the evaluation data, and returning their
  (`sample_weight`-weighted) average.
* Selecting `average=None` will return an array with the score for each
  class.

While multiclass data is provided to the metric, like binary targets, as an
array of class labels, multilabel data is specified as an indicator matrix,
in which cell `[i, j]` has value 1 if sample `i` has label `j` and value
0 otherwise.

### 3.4.4.2. Accuracy score

The `accuracy_score` function computes the
accuracy, either the fraction
(default) or the count (normalize=False) of correct predictions.

In multilabel classification, the function returns the subset accuracy. If
the entire set of predicted labels for a sample strictly match with the true
set of labels, then the subset accuracy is 1.0; otherwise it is 0.0.

If \(\hat{y}_i\) is the predicted value of
the \(i\)-th sample and \(y_i\) is the corresponding true value,
then the fraction of correct predictions over \(n_\text{samples}\) is
defined as

\[\texttt{accuracy}(y, \hat{y}) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} 1(\hat{y}_i = y_i)\]

where \(1(x)\) is the indicator function.

```
>>> import numpy as np
>>> from sklearn.metrics import accuracy_score
>>> y_pred = [0, 2, 1, 3]
>>> y_true = [0, 1, 2, 3]
>>> accuracy_score(y_true, y_pred)
0.5
>>> accuracy_score(y_true, y_pred, normalize=False)
2.0
```

In the multilabel case with binary label indicators:

```
>>> accuracy_score(np.array([[0, 1], [1, 1]]), np.ones((2, 2)))
0.5
```

Examples

* See Test with permutations the significance of a classification score
  for an example of accuracy score usage using permutations of
  the dataset.

### 3.4.4.3. Top-k accuracy score

The `top_k_accuracy_score` function is a generalization of
`accuracy_score`. The difference is that a prediction is considered
correct as long as the true label is associated with one of the `k` highest
predicted scores. `accuracy_score` is the special case of `k = 1`.

The function covers the binary and multiclass classification cases but not the
multilabel case.

If \(\hat{f}_{i,j}\) is the predicted class for the \(i\)-th sample
corresponding to the \(j\)-th largest predicted score and \(y_i\) is the
corresponding true value, then the fraction of correct predictions over
\(n_\text{samples}\) is defined as

\[\texttt{top-k accuracy}(y, \hat{f}) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} \sum_{j=1}^{k} 1(\hat{f}_{i,j} = y_i)\]

where \(k\) is the number of guesses allowed and \(1(x)\) is the
indicator function.

```
>>> import numpy as np
>>> from sklearn.metrics import top_k_accuracy_score
>>> y_true = np.array([0, 1, 2, 2])
>>> y_score = np.array([[0.5, 0.2, 0.2],
...                     [0.3, 0.4, 0.2],
...                     [0.2, 0.4, 0.3],
...                     [0.7, 0.2, 0.1]])
>>> top_k_accuracy_score(y_true, y_score, k=2)
0.75
>>> # Not normalizing gives the number of "correctly" classified samples
>>> top_k_accuracy_score(y_true, y_score, k=2, normalize=False)
3.0
```

### 3.4.4.4. Balanced accuracy score

The `balanced_accuracy_score` function computes the balanced accuracy, which avoids inflated
performance estimates on imbalanced datasets. It is the macro-average of recall
scores per class or, equivalently, raw accuracy where each sample is weighted
according to the inverse prevalence of its true class.
Thus for balanced datasets, the score is equal to accuracy.

In the binary case, balanced accuracy is equal to the arithmetic mean of
sensitivity
(true positive rate) and specificity (true negative
rate), or the area under the ROC curve with binary predictions rather than
scores:

\[\texttt{balanced-accuracy} = \frac{1}{2}\left( \frac{TP}{TP + FN} + \frac{TN}{TN + FP}\right )\]

If the classifier performs equally well on either class, this term reduces to
the conventional accuracy (i.e., the number of correct predictions divided by
the total number of predictions).

In contrast, if the conventional accuracy is above chance only because the
classifier takes advantage of an imbalanced test set, then the balanced
accuracy, as appropriate, will drop to \(\frac{1}{n\_classes}\).

The score ranges from 0 to 1, or when `adjusted=True` is used, it is rescaled to
the range \(\frac{1}{1 - n\_classes}\) to 1, inclusive, with
performance at random scoring 0.

If \(y_i\) is the true value of the \(i\)-th sample, and \(w_i\)
is the corresponding sample weight, then we adjust the sample weight to:

\[\hat{w}_i = \frac{w_i}{\sum_j{1(y_j = y_i) w_j}}\]

where \(1(x)\) is the indicator function.
Given predicted \(\hat{y}_i\) for sample \(i\), balanced accuracy is
defined as:

\[\texttt{balanced-accuracy}(y, \hat{y}, w) = \frac{1}{\sum{\hat{w}_i}} \sum_i 1(\hat{y}_i = y_i) \hat{w}_i\]

With `adjusted=True`, balanced accuracy reports the relative increase from
\(\texttt{balanced-accuracy}(y, \mathbf{0}, w) =
\frac{1}{n\_classes}\). In the binary case, this is also known as
Youden’s J statistic,
or *informedness*.

Note

The multiclass definition here seems the most reasonable extension of the
metric used in binary classification, though there is no certain consensus
in the literature:

* Our definition: [Mosley2013], [Kelleher2015] and [Guyon2015], where
  [Guyon2015] adopt the adjusted version to ensure that random predictions
  have a score of \(0\) and perfect predictions have a score of \(1\).
* Class balanced accuracy as described in [Mosley2013]: the minimum between the precision
  and the recall for each class is computed. Those values are then averaged over the total
  number of classes to get the balanced accuracy.
* Balanced Accuracy as described in [Urbanowicz2015]: the average of sensitivity and specificity
  is computed for each class and then averaged over total number of classes.

References

[Guyon2015]
(1,2)

I. Guyon, K. Bennett, G. Cawley, H.J. Escalante, S. Escalera, T.K. Ho, N. Macià,
B. Ray, M. Saeed, A.R. Statnikov, E. Viegas, Design of the 2015 ChaLearn AutoML Challenge, IJCNN 2015.

[Mosley2013]
(1,2)

L. Mosley, A balanced approach to the multi-class imbalance problem, PhD thesis, Iowa State University, 2013.

[Kelleher2015]

John. D. Kelleher, Brian Mac Namee, Aoife D’Arcy, Fundamentals of
Machine Learning for Predictive Data Analytics: Algorithms, Worked Examples,
and Case Studies,
2015.

[Urbanowicz2015]

Urbanowicz R.J., Moore, J.H. ExSTraCS 2.0: description
and evaluation of a scalable learning classifier
system, Evol. Intel. (2015) 8: 89.

### 3.4.4.5. Cohen’s kappa

The function `cohen_kappa_score` computes Cohen’s kappa statistic.
This measure is intended to compare labelings by different human annotators,
not a classifier versus a ground truth.

The kappa score is a number between -1 and 1.
Scores above .8 are generally considered good agreement;
zero or lower means no agreement (practically random labels).

Kappa scores can be computed for binary or multiclass problems,
but not for multilabel problems (except by manually computing a per-label score)
and not for more than two annotators.

```
>>> from sklearn.metrics import cohen_kappa_score
>>> labeling1 = [2, 0, 2, 2, 0, 1]
>>> labeling2 = [0, 0, 2, 2, 0, 2]
>>> cohen_kappa_score(labeling1, labeling2)
0.4285714285714286
```

### 3.4.4.6. Confusion matrix

The `confusion_matrix` function evaluates
classification accuracy by computing the confusion matrix with each row corresponding
to the true class (Wikipedia and other references may use different convention
for axes).

By definition, entry \(i, j\) in a confusion matrix is
the number of observations actually in group \(i\), but
predicted to be in group \(j\). Here is an example:

```
>>> from sklearn.metrics import confusion_matrix
>>> y_true = [2, 0, 2, 2, 0, 1]
>>> y_pred = [0, 0, 2, 2, 0, 2]
>>> confusion_matrix(y_true, y_pred)
array([[2, 0, 0],
       [0, 0, 1],
       [1, 0, 2]])
```

`ConfusionMatrixDisplay` can be used to visually represent a confusion
matrix as shown in the
Evaluate the performance of a classifier with Confusion Matrix
example, which creates the following figure:

The parameter `normalize` allows to report ratios instead of counts. The
confusion matrix can be normalized in 3 different ways: `'pred'`, `'true'`,
and `'all'` which will divide the counts by the sum of each columns, rows, or
the entire matrix, respectively.

```
>>> y_true = [0, 0, 0, 1, 1, 1, 1, 1]
>>> y_pred = [0, 1, 0, 1, 0, 1, 0, 1]
>>> confusion_matrix(y_true, y_pred, normalize='all')
array([[0.25 , 0.125],
       [0.25 , 0.375]])
```

For binary problems, we can get counts of true negatives, false positives,
false negatives and true positives as follows:

```
>>> y_true = [0, 0, 0, 1, 1, 1, 1, 1]
>>> y_pred = [0, 1, 0, 1, 0, 1, 0, 1]
>>> tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel().tolist()
>>> tn, fp, fn, tp
(2, 1, 2, 3)
```

With `confusion_matrix_at_thresholds` we can get true negatives, false positives,
false negatives and true positives for different thresholds:

```
>>> from sklearn.metrics import confusion_matrix_at_thresholds
>>> y_true = np.array([0., 0., 1., 1.])
>>> y_score = np.array([0.1, 0.4, 0.35, 0.8])
>>> tns, fps, fns, tps, thresholds = confusion_matrix_at_thresholds(y_true, y_score)
>>> tns
array([2., 1., 1., 0.])
>>> fps
array([0., 1., 1., 2.])
>>> fns
array([1., 1., 0., 0.])
>>> tps
array([1., 1., 2., 2.])
>>> thresholds
array([0.8, 0.4, 0.35, 0.1])
```

Note that the thresholds consist of distinct `y_score` values, in decreasing order.

Examples

* See Evaluate the performance of a classifier with Confusion Matrix
  for an example of using a confusion matrix to evaluate classifier output
  quality.
* See Recognizing hand-written digits
  for an example of using a confusion matrix to classify
  hand-written digits.
* See Classification of text documents using sparse features
  for an example of using a confusion matrix to classify text
  documents.

### 3.4.4.7. Classification report

The `classification_report` function builds a text report showing the
main classification metrics. Here is a small example with custom `target_names`
and inferred labels:

```
>>> from sklearn.metrics import classification_report
>>> y_true = [0, 1, 2, 2, 0]
>>> y_pred = [0, 0, 2, 1, 0]
>>> target_names = ['class 0', 'class 1', 'class 2']
>>> print(classification_report(y_true, y_pred, target_names=target_names))
              precision    recall  f1-score   support

     class 0       0.67      1.00      0.80         2
     class 1       0.00      0.00      0.00         1
     class 2       1.00      0.50      0.67         2

    accuracy                           0.60         5
   macro avg       0.56      0.50      0.49         5
weighted avg       0.67      0.60      0.59         5
```

Examples

* See Recognizing hand-written digits
  for an example of classification report usage for
  hand-written digits.
* See Custom refit strategy of a grid search with cross-validation
  for an example of classification report usage for
  grid search with nested cross-validation.

### 3.4.4.8. Hamming loss

The `hamming_loss` computes the average Hamming loss or Hamming
distance between two sets
of samples.

If \(\hat{y}_{i,j}\) is the predicted value for the \(j\)-th label of a
given sample \(i\), \(y_{i,j}\) is the corresponding true value,
\(n_\text{samples}\) is the number of samples and \(n_\text{labels}\)
is the number of labels, then the Hamming loss \(L_{Hamming}\) is defined
as:

\[L_{Hamming}(y, \hat{y}) = \frac{1}{n_\text{samples} \* n_\text{labels}} \sum_{i=0}^{n_\text{samples}-1} \sum_{j=0}^{n_\text{labels} - 1} 1(\hat{y}_{i,j} \not= y_{i,j})\]

where \(1(x)\) is the indicator function.

The equation above does not hold true in the case of multiclass classification.
Please refer to the note below for more information.

```
>>> from sklearn.metrics import hamming_loss
>>> y_pred = [1, 2, 3, 4]
>>> y_true = [2, 2, 3, 4]
>>> hamming_loss(y_true, y_pred)
0.25
```

In the multilabel case with binary label indicators:

```
>>> hamming_loss(np.array([[0, 1], [1, 1]]), np.zeros((2, 2)))
0.75
```

Note

In multiclass classification, the Hamming loss corresponds to the Hamming
distance between `y_true` and `y_pred` which is similar to the
Zero one loss function. However, while zero-one loss penalizes
prediction sets that do not strictly match true sets, the Hamming loss
penalizes individual labels. Thus the Hamming loss, upper bounded by the zero-one
loss, is always between zero and one, inclusive; and predicting a proper subset
or superset of the true labels will give a Hamming loss between
zero and one, exclusive.

### 3.4.4.9. Precision, recall and F-measures

Intuitively, precision is the ability
of the classifier not to label as positive a sample that is negative, and
recall is the
ability of the classifier to find all the positive samples.

The F-measure
(\(F_\beta\) and \(F_1\) measures) can be interpreted as a weighted
harmonic mean of the precision and recall. A
\(F_\beta\) measure reaches its best value at 1 and its worst score at 0.
With \(\beta = 1\), \(F_\beta\) and
\(F_1\) are equivalent, and the recall and the precision are equally important.

The `precision_recall_curve` computes a precision-recall curve
from the ground truth label and a score given by the classifier
by varying a decision threshold.

The `average_precision_score` function computes the
average precision
(AP) from prediction scores. The value is between 0 and 1 and higher is better.
AP is defined as

\[\text{AP} = \sum_n (R_n - R_{n-1}) P_n\]

where \(P_n\) and \(R_n\) are the precision and recall at the
nth threshold. With random predictions, the AP is the fraction of positive
samples.

References [Manning2008] and [Everingham2010] present alternative variants of
AP that interpolate the precision-recall curve. Currently,
`average_precision_score` does not implement any interpolated variant.
References [Davis2006] and [Flach2015] describe why a linear interpolation of
points on the precision-recall curve provides an overly-optimistic measure of
classifier performance. This linear interpolation is used when computing area
under the curve with the trapezoidal rule in `auc`. [Chen2024]
benchmarks different interpolation strategies to demonstrate the effects.

Several functions allow you to analyze the precision, recall and F-measures
score:

|  |  |
| --- | --- |
| `average_precision_score`(y_true, y_score, \*) | Compute average precision (AP) from prediction scores. |
| `f1_score`(y_true, y_pred, \*[, labels, ...]) | Compute the F1 score, also known as balanced F-score or F-measure. |
| `fbeta_score`(y_true, y_pred, \*, beta[, ...]) | Compute the F-beta score. |
| `precision_recall_curve`(y_true, y_score, \*[, ...]) | Compute precision-recall pairs for different probability thresholds. |
| `precision_recall_fscore_support`(y_true, ...) | Compute precision, recall, F-measure and support for each class. |
| `precision_score`(y_true, y_pred, \*[, labels, ...]) | Compute the precision. |
| `recall_score`(y_true, y_pred, \*[, labels, ...]) | Compute the recall. |

Note that the `precision_recall_curve` function is restricted to the
binary case. The `average_precision_score` function supports multiclass
and multilabel formats by computing each class score in a One-vs-the-rest (OvR)
fashion and averaging them or not depending of its `average` argument value.

The `PrecisionRecallDisplay.from_estimator` and
`PrecisionRecallDisplay.from_predictions` functions will plot the
precision-recall curve as follows.

Examples

* See Custom refit strategy of a grid search with cross-validation
  for an example of `precision_score` and `recall_score` usage
  to estimate parameters using grid search with nested cross-validation.
* See Precision-Recall
  for an example of `precision_recall_curve` usage to evaluate
  classifier output quality.

References

[Manning2008]

C.D. Manning, P. Raghavan, H. Schütze, Introduction to Information Retrieval,
2008.

[Everingham2010]

M. Everingham, L. Van Gool, C.K.I. Williams, J. Winn, A. Zisserman,
The Pascal Visual Object Classes (VOC) Challenge,
IJCV 2010.

[Davis2006]

J. Davis, M. Goadrich, The Relationship Between Precision-Recall and ROC Curves,
ICML 2006.

[Flach2015]

P.A. Flach, M. Kull, Precision-Recall-Gain Curves: PR Analysis Done Right,
NIPS 2015.

[Chen2024]

W. Chen, C. Miao, Z. Zhang, C.S. Fung, R. Wang, Y. Chen, Y. Qian, L. Cheng, K.Y. Yip, S.K
Tsui, Q. Cao, Commonly used software tools produce conflicting and overly-optimistic AUPRC values, Genome Biology 2024.

#### 3.4.4.9.1. Binary classification

In a binary classification task, the terms ‘’positive’’ and ‘’negative’’ refer
to the classifier’s prediction, and the terms ‘’true’’ and ‘’false’’ refer to
whether that prediction corresponds to the external judgment (sometimes known
as the ‘’observation’’). Given these definitions, we can formulate the
following table:

|  |  |  |
| --- | --- | --- |
|  | Actual class (observation) | |
| Predicted class (expectation) | tp (true positive) Correct result | fp (false positive) Unexpected result |
| fn (false negative) Missing result | tn (true negative) Correct absence of result |

In this context, we can define the notions of precision and recall:

\[\text{precision} = \frac{\text{tp}}{\text{tp} + \text{fp}},\]

\[\text{recall} = \frac{\text{tp}}{\text{tp} + \text{fn}},\]

(Sometimes recall is also called ‘’sensitivity’’)

F-measure is the weighted harmonic mean of precision and recall, with precision’s
contribution to the mean weighted by some parameter \(\beta\):

\[F_\beta = (1 + \beta^2) \frac{\text{precision} \times \text{recall}}{\beta^2 \text{precision} + \text{recall}}\]

To avoid division by zero when precision and recall are zero, Scikit-Learn calculates F-measure with this
otherwise-equivalent formula:

\[F_\beta = \frac{(1 + \beta^2) \text{tp}}{(1 + \beta^2) \text{tp} + \text{fp} + \beta^2 \text{fn}}\]

Note that this formula is still undefined when there are no true positives, false
positives, or false negatives. By default, F-1 for a set of exclusively true negatives
is calculated as 0, however this behavior can be changed using the `zero_division`
parameter.
Here are some small examples in binary classification:

```
>>> from sklearn import metrics
>>> y_pred = [0, 1, 0, 0]
>>> y_true = [0, 1, 0, 1]
>>> metrics.precision_score(y_true, y_pred)
1.0
>>> metrics.recall_score(y_true, y_pred)
0.5
>>> metrics.f1_score(y_true, y_pred)
0.66
>>> metrics.fbeta_score(y_true, y_pred, beta=0.5)
0.83
>>> metrics.fbeta_score(y_true, y_pred, beta=1)
0.66
>>> metrics.fbeta_score(y_true, y_pred, beta=2)
0.55
>>> metrics.precision_recall_fscore_support(y_true, y_pred, beta=0.5)
(array([0.66, 1.        ]), array([1. , 0.5]), array([0.71, 0.83]), array([2, 2]))


>>> import numpy as np
>>> from sklearn.metrics import precision_recall_curve
>>> from sklearn.metrics import average_precision_score
>>> y_true = np.array([0, 0, 1, 1])
>>> y_scores = np.array([0.1, 0.4, 0.35, 0.8])
>>> precision, recall, threshold = precision_recall_curve(y_true, y_scores)
>>> precision
array([0.5       , 0.66, 0.5       , 1.        , 1.        ])
>>> recall
array([1. , 1. , 0.5, 0.5, 0. ])
>>> threshold
array([0.1 , 0.35, 0.4 , 0.8 ])
>>> average_precision_score(y_true, y_scores)
0.83
```

#### 3.4.4.9.2. Multiclass and multilabel classification

In a multiclass and multilabel classification task, the notions of precision,
recall, and F-measures can be applied to each label independently.
There are a few ways to combine results across labels,
specified by the `average` argument to the
`average_precision_score`, `f1_score`,
`fbeta_score`, `precision_recall_fscore_support`,
`precision_score` and `recall_score` functions, as described
above.

Note the following behaviors when averaging:

* If all labels are included, “micro”-averaging in a multiclass setting will produce
  precision, recall and \(F\) that are all identical to accuracy.
* “weighted” averaging may produce an F-score that is not between precision and recall.
* “macro” averaging for F-measures is calculated as the arithmetic mean over
  per-label/class F-measures, not the harmonic mean over the arithmetic precision and
  recall means. Both calculations can be seen in the literature but are not equivalent,
  see [OB2019] for details.

To make this more explicit, consider the following notation:

* \(y\) the set of *true* \((sample, label)\) pairs
* \(\hat{y}\) the set of *predicted* \((sample, label)\) pairs
* \(L\) the set of labels
* \(S\) the set of samples
* \(y_s\) the subset of \(y\) with sample \(s\),
  i.e. \(y_s := \left\{(s', l) \in y | s' = s\right\}\)
* \(y_l\) the subset of \(y\) with label \(l\)
* similarly, \(\hat{y}_s\) and \(\hat{y}_l\) are subsets of
  \(\hat{y}\)
* \(P(A, B) := \frac{\left| A \cap B \right|}{\left|B\right|}\) for some
  sets \(A\) and \(B\)
* \(R(A, B) := \frac{\left| A \cap B \right|}{\left|A\right|}\)
  (Conventions vary on handling \(A = \emptyset\); this implementation uses
  \(R(A, B):=0\), and similar for \(P\).)
* \(F_\beta(A, B) := \left(1 + \beta^2\right) \frac{P(A, B) \times R(A, B)}{\beta^2 P(A, B) + R(A, B)}\)

Then the metrics are defined as:

| `average` | Precision | Recall | F_beta |
| --- | --- | --- | --- |
| `"micro"` | \(P(y, \hat{y})\) | \(R(y, \hat{y})\) | \(F_\beta(y, \hat{y})\) |
| `"samples"` | \(\frac{1}{\left|S\right|} \sum_{s \in S} P(y_s, \hat{y}_s)\) | \(\frac{1}{\left|S\right|} \sum_{s \in S} R(y_s, \hat{y}_s)\) | \(\frac{1}{\left|S\right|} \sum_{s \in S} F_\beta(y_s, \hat{y}_s)\) |
| `"macro"` | \(\frac{1}{\left|L\right|} \sum_{l \in L} P(y_l, \hat{y}_l)\) | \(\frac{1}{\left|L\right|} \sum_{l \in L} R(y_l, \hat{y}_l)\) | \(\frac{1}{\left|L\right|} \sum_{l \in L} F_\beta(y_l, \hat{y}_l)\) |
| `"weighted"` | \(\frac{1}{\sum_{l \in L} \left|y_l\right|} \sum_{l \in L} \left|y_l\right| P(y_l, \hat{y}_l)\) | \(\frac{1}{\sum_{l \in L} \left|y_l\right|} \sum_{l \in L} \left|y_l\right| R(y_l, \hat{y}_l)\) | \(\frac{1}{\sum_{l \in L} \left|y_l\right|} \sum_{l \in L} \left|y_l\right| F_\beta(y_l, \hat{y}_l)\) |
| `None` | \(\langle P(y_l, \hat{y}_l) | l \in L \rangle\) | \(\langle R(y_l, \hat{y}_l) | l \in L \rangle\) | \(\langle F_\beta(y_l, \hat{y}_l) | l \in L \rangle\) |

```
>>> from sklearn import metrics
>>> y_true = [0, 1, 2, 0, 1, 2]
>>> y_pred = [0, 2, 1, 0, 0, 1]
>>> metrics.precision_score(y_true, y_pred, average='macro')
0.22
>>> metrics.recall_score(y_true, y_pred, average='micro')
0.33
>>> metrics.f1_score(y_true, y_pred, average='weighted')
0.267
>>> metrics.fbeta_score(y_true, y_pred, average='macro', beta=0.5)
0.238
>>> metrics.precision_recall_fscore_support(y_true, y_pred, beta=0.5, average=None)
(array([0.667, 0., 0.]), array([1., 0., 0.]), array([0.714, 0., 0.]), array([2, 2, 2]))
```

For multiclass classification with a “negative class”, it is possible to exclude some labels:

```
>>> metrics.recall_score(y_true, y_pred, labels=[1, 2], average='micro')
... # excluding 0, no labels were correctly recalled
0.0
```

Similarly, labels not present in the data sample may be accounted for in macro-averaging.

```
>>> metrics.precision_score(y_true, y_pred, labels=[0, 1, 2, 3], average='macro')
0.166
```

References

[OB2019]

Opitz, J., & Burst, S. (2019). “Macro f1 and macro f1.”

### 3.4.4.10. Jaccard similarity coefficient score

The `jaccard_score` function computes the average of Jaccard similarity
coefficients, also called the
Jaccard index, between pairs of label sets.

The Jaccard similarity coefficient with a ground truth label set \(y\) and
predicted label set \(\hat{y}\), is defined as

\[J(y, \hat{y}) = \frac{|y \cap \hat{y}|}{|y \cup \hat{y}|}.\]

The `jaccard_score` (like `precision_recall_fscore_support`) applies
natively to binary targets. By computing it set-wise it can be extended to apply
to multilabel and multiclass through the use of `average` (see
above).

In the binary case:

```
>>> import numpy as np
>>> from sklearn.metrics import jaccard_score
>>> y_true = np.array([[0, 1, 1],
...                    [1, 1, 0]])
>>> y_pred = np.array([[1, 1, 1],
...                    [1, 0, 0]])
>>> jaccard_score(y_true[0], y_pred[0])
0.6666
```

In the 2D comparison case (e.g. image similarity):

```
>>> jaccard_score(y_true, y_pred, average="micro")
0.6
```

In the multilabel case with binary label indicators:

```
>>> jaccard_score(y_true, y_pred, average='samples')
0.5833
>>> jaccard_score(y_true, y_pred, average='macro')
0.6666
>>> jaccard_score(y_true, y_pred, average=None)
array([0.5, 0.5, 1. ])
```

Multiclass problems are binarized and treated like the corresponding
multilabel problem:

```
>>> y_pred = [0, 2, 1, 2]
>>> y_true = [0, 1, 2, 2]
>>> jaccard_score(y_true, y_pred, average=None)
array([1. , 0. , 0.33])
>>> jaccard_score(y_true, y_pred, average='macro')
0.44
>>> jaccard_score(y_true, y_pred, average='micro')
0.33
```

### 3.4.4.11. Hinge loss

The `hinge_loss` function computes the average distance between
the model and the data using
hinge loss, a one-sided metric
that considers only prediction errors. (Hinge
loss is used in maximal margin classifiers such as support vector machines.)

If the true label \(y_i\) of a binary classification task is encoded as
\(y_i=\left\{-1, +1\right\}\) for every sample \(i\); and \(w_i\)
is the corresponding predicted decision (an array of shape (`n_samples`,) as
output by the `decision_function` method), then the hinge loss is defined as:

\[L_\text{Hinge}(y, w) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} \max\left\{1 - w_i y_i, 0\right\}\]

If there are more than two labels, `hinge_loss` uses a multiclass variant
due to Crammer & Singer.
Here is
the paper describing it.

In this case the predicted decision is an array of shape (`n_samples`,
`n_labels`). If \(w_{i, y_i}\) is the predicted decision for the true label
\(y_i\) of the \(i\)-th sample; and
\(\hat{w}_{i, y_i} = \max\left\{w_{i, y_j}~|~y_j \ne y_i \right\}\)
is the maximum of the
predicted decisions for all the other labels, then the multi-class hinge loss
is defined by:

\[L_\text{Hinge}(y, w) = \frac{1}{n_\text{samples}}
\sum_{i=0}^{n_\text{samples}-1} \max\left\{1 + \hat{w}_{i, y_i}
- w_{i, y_i}, 0\right\}\]

Here is a small example demonstrating the use of the `hinge_loss` function
with an svm classifier in a binary class problem:

```
>>> from sklearn import svm
>>> from sklearn.metrics import hinge_loss
>>> X = [[0], [1]]
>>> y = [-1, 1]
>>> est = svm.LinearSVC(random_state=0)
>>> est.fit(X, y)
LinearSVC(random_state=0)
>>> pred_decision = est.decision_function([[-2], [3], [0.5]])
>>> pred_decision
array([-2.18,  2.36,  0.09])
>>> hinge_loss([-1, 1, 1], pred_decision)
0.3
```

Here is an example demonstrating the use of the `hinge_loss` function
with an svm classifier in a multiclass problem:

```
>>> X = np.array([[0], [1], [2], [3]])
>>> Y = np.array([0, 1, 2, 3])
>>> labels = np.array([0, 1, 2, 3])
>>> est = svm.LinearSVC()
>>> est.fit(X, Y)
LinearSVC()
>>> pred_decision = est.decision_function([[-1], [2], [3]])
>>> y_true = [0, 2, 3]
>>> hinge_loss(y_true, pred_decision, labels=labels)
0.56
```

### 3.4.4.12. Log loss

Log loss, also called logistic regression loss or
cross-entropy loss, is defined on probability estimates. It is
commonly used in (multinomial) logistic regression and neural networks, as well
as in some variants of expectation-maximization, and can be used to evaluate the
probability outputs (`predict_proba`) of a classifier instead of its
discrete predictions.

For binary classification with a true label \(y \in \{0,1\}\)
and a probability estimate \(\hat{p} \approx \operatorname{Pr}(y = 1)\),
the log loss per sample is the negative log-likelihood
of the classifier given the true label:

\[L_{\log}(y, \hat{p}) = -\log \operatorname{Pr}(y|\hat{p}) = -(y \log (\hat{p}) + (1 - y) \log (1 - \hat{p}))\]

This extends to the multiclass case as follows.
Let the true labels for a set of samples
be encoded as a 1-of-K binary indicator matrix \(Y\),
i.e., \(y_{i,k} = 1\) if sample \(i\) has label \(k\)
taken from a set of \(K\) labels.
Let \(\hat{P}\) be a matrix of probability estimates,
with elements \(\hat{p}_{i,k} \approx \operatorname{Pr}(y_{i,k} = 1)\).
Then the log loss of the whole set is

\[L_{\log}(Y, \hat{P}) = -\log \operatorname{Pr}(Y|\hat{P}) = - \frac{1}{N} \sum_{i=0}^{N-1} \sum_{k=0}^{K-1} y_{i,k} \log \hat{p}_{i,k}\]

To see how this generalizes the binary log loss given above,
note that in the binary case,
\(\hat{p}_{i,0} = 1 - \hat{p}_{i,1}\) and \(y_{i,0} = 1 - y_{i,1}\),
so expanding the inner sum over \(y_{i,k} \in \{0,1\}\)
gives the binary log loss.

The `log_loss` function computes log loss given a list of ground-truth
labels and a probability matrix, as returned by an estimator’s `predict_proba`
method.

```
>>> from sklearn.metrics import log_loss
>>> y_true = [0, 0, 1, 1]
>>> y_proba = [[.9, .1], [.8, .2], [.3, .7], [.01, .99]]
>>> log_loss(y_true, y_proba)
0.1738
```

The first `[.9, .1]` in `y_proba` denotes 90% probability that the first
sample has label 0. The log loss is non-negative.

### 3.4.4.13. Matthews correlation coefficient

The `matthews_corrcoef` function computes the
Matthew’s correlation coefficient (MCC)
for binary classes. Quoting Wikipedia:

> “The Matthews correlation coefficient is used in machine learning as a
> measure of the quality of binary (two-class) classifications. It takes
> into account true and false positives and negatives and is generally
> regarded as a balanced measure which can be used even if the classes are
> of very different sizes. The MCC is in essence a correlation coefficient
> value between -1 and +1. A coefficient of +1 represents a perfect
> prediction, 0 an average random prediction and -1 an inverse prediction.
> The statistic is also known as the phi coefficient.”

In the binary (two-class) case, \(tp\), \(tn\), \(fp\) and
\(fn\) are respectively the number of true positives, true negatives, false
positives and false negatives, the MCC is defined as

\[MCC = \frac{tp \times tn - fp \times fn}{\sqrt{(tp + fp)(tp + fn)(tn + fp)(tn + fn)}}.\]

In the multiclass case, the Matthews correlation coefficient can be defined in terms of a
`confusion_matrix` \(C\) for \(K\) classes. To simplify the
definition consider the following intermediate variables:

* \(t_k=\sum_{i}^{K} C_{ik}\) the number of times class \(k\) truly occurred,
* \(p_k=\sum_{i}^{K} C_{ki}\) the number of times class \(k\) was predicted,
* \(c=\sum_{k}^{K} C_{kk}\) the total number of samples correctly predicted,
* \(s=\sum_{i}^{K} \sum_{j}^{K} C_{ij}\) the total number of samples.

Then the multiclass MCC is defined as:

\[MCC = \frac{
c \times s - \sum_{k}^{K} p_k \times t_k
}{\sqrt{
(s^2 - \sum_{k}^{K} p_k^2) \times
(s^2 - \sum_{k}^{K} t_k^2)
}}\]

When there are more than two labels, the value of the MCC will no longer range
between -1 and +1. Instead the minimum value will be somewhere between -1 and 0
depending on the number and distribution of ground truth labels. The maximum
value is always +1.
For additional information, see [WikipediaMCC2021].

Here is a small example illustrating the usage of the `matthews_corrcoef`
function:

```
>>> from sklearn.metrics import matthews_corrcoef
>>> y_true = [+1, +1, +1, -1]
>>> y_pred = [+1, -1, +1, +1]
>>> matthews_corrcoef(y_true, y_pred)
-0.33
```

References

[WikipediaMCC2021]

Wikipedia contributors. Phi coefficient.
Wikipedia, The Free Encyclopedia. April 21, 2021, 12:21 CEST.
Available at: https://en.wikipedia.org/wiki/Phi_coefficient
Accessed April 21, 2021.

### 3.4.4.14. Multi-label confusion matrix

The `multilabel_confusion_matrix` function computes class-wise (default)
or sample-wise (samplewise=True) multilabel confusion matrix to evaluate
the accuracy of a classification. multilabel_confusion_matrix also treats
multiclass data as if it were multilabel, as this is a transformation commonly
applied to evaluate multiclass problems with binary classification metrics
(such as precision, recall, etc.).

When calculating class-wise multilabel confusion matrix \(C\), the
count of true negatives for class \(i\) is \(C_{i,0,0}\), false
negatives is \(C_{i,1,0}\), true positives is \(C_{i,1,1}\)
and false positives is \(C_{i,0,1}\).

Here is an example demonstrating the use of the
`multilabel_confusion_matrix` function with
multilabel indicator matrix input:

```
>>> import numpy as np
>>> from sklearn.metrics import multilabel_confusion_matrix
>>> y_true = np.array([[1, 0, 1],
...                    [0, 1, 0]])
>>> y_pred = np.array([[1, 0, 0],
...                    [0, 1, 1]])
>>> multilabel_confusion_matrix(y_true, y_pred)
array([[[1, 0],
        [0, 1]],

       [[1, 0],
        [0, 1]],

       [[0, 1],
        [1, 0]]])
```

Or a confusion matrix can be constructed for each sample’s labels:

```
>>> multilabel_confusion_matrix(y_true, y_pred, samplewise=True)
array([[[1, 0],
        [1, 1]],

       [[1, 1],
        [0, 1]]])
```

Here is an example demonstrating the use of the
`multilabel_confusion_matrix` function with
multiclass input:

```
>>> y_true = ["cat", "ant", "cat", "cat", "ant", "bird"]
>>> y_pred = ["ant", "ant", "cat", "cat", "ant", "cat"]
>>> multilabel_confusion_matrix(y_true, y_pred,
...                             labels=["ant", "bird", "cat"])
array([[[3, 1],
        [0, 2]],

       [[5, 0],
        [1, 0]],

       [[2, 1],
        [1, 2]]])
```

Here are some examples demonstrating the use of the
`multilabel_confusion_matrix` function to calculate recall
(or sensitivity), specificity, fall out and miss rate for each class in a
problem with multilabel indicator matrix input.

Calculating
recall
(also called the true positive rate or the sensitivity) for each class:

```
>>> y_true = np.array([[0, 0, 1],
...                    [0, 1, 0],
...                    [1, 1, 0]])
>>> y_pred = np.array([[0, 1, 0],
...                    [0, 0, 1],
...                    [1, 1, 0]])
>>> mcm = multilabel_confusion_matrix(y_true, y_pred)
>>> tn = mcm[:, 0, 0]
>>> tp = mcm[:, 1, 1]
>>> fn = mcm[:, 1, 0]
>>> fp = mcm[:, 0, 1]
>>> tp / (tp + fn)
array([1. , 0.5, 0. ])
```

Calculating
specificity
(also called the true negative rate) for each class:

```
>>> tn / (tn + fp)
array([1. , 0. , 0.5])
```

Calculating fall out
(also called the false positive rate) for each class:

```
>>> fp / (fp + tn)
array([0. , 1. , 0.5])
```

Calculating miss rate
(also called the false negative rate) for each class:

```
>>> fn / (fn + tp)
array([0. , 0.5, 1. ])
```

### 3.4.4.15. Receiver operating characteristic (ROC)

The function `roc_curve` computes the
receiver operating characteristic curve, or ROC curve.
Quoting Wikipedia :

> “A receiver operating characteristic (ROC), or simply ROC curve, is a
> graphical plot which illustrates the performance of a binary classifier
> system as its discrimination threshold is varied. It is created by plotting
> the fraction of true positives out of the positives (TPR = true positive
> rate) vs. the fraction of false positives out of the negatives (FPR = false
> positive rate), at various threshold settings. TPR is also known as
> sensitivity, and FPR is one minus the specificity or true negative rate.”

This function requires the true binary value and the target scores, which can
either be probability estimates of the positive class or non-thresholded decision values
(as returned by decision_function on some classifiers). Here is a small example
of how to use the `roc_curve` function:

```
>>> import numpy as np
>>> from sklearn.metrics import roc_curve
>>> y = np.array([1, 1, 2, 2])
>>> scores = np.array([0.1, 0.4, 0.35, 0.8])
>>> fpr, tpr, thresholds = roc_curve(y, scores, pos_label=2)
>>> fpr
array([0. , 0. , 0.5, 0.5, 1. ])
>>> tpr
array([0. , 0.5, 0.5, 1. , 1. ])
>>> thresholds
array([ inf, 0.8 , 0.4 , 0.35, 0.1 ])
```

Compared to metrics such as the subset accuracy, the Hamming loss, or the
F1 score, ROC doesn’t require optimizing a threshold for each label.

The `roc_auc_score` function, denoted by ROC-AUC or AUROC, computes the
area under the ROC curve. By doing so, the curve information is summarized in
one number.

The following figure shows the ROC curve and ROC-AUC score for a classifier
aimed to distinguish the virginica flower from the rest of the species in the
Iris plants dataset:

For more information see the Wikipedia article on AUC.

#### 3.4.4.15.1. Binary case

In the **binary case**, you can either provide the probability estimates, using
the `classifier.predict_proba()` method, or the non-thresholded decision values
given by the `classifier.decision_function()` method. In the case of providing
the probability estimates, the probability of the class with the
“greater label” should be provided. The “greater label” corresponds to
`classifier.classes_[1]` and thus `classifier.predict_proba(X)[:, 1]`.
Therefore, the `y_score` parameter is of size (n_samples,).

```
>>> from sklearn.datasets import load_breast_cancer
>>> from sklearn.linear_model import LogisticRegression
>>> from sklearn.metrics import roc_auc_score
>>> X, y = load_breast_cancer(return_X_y=True)
>>> clf = LogisticRegression().fit(X, y)
>>> clf.classes_
array([0, 1])
```

We can use the probability estimates corresponding to `clf.classes_[1]`.

```
>>> y_score = clf.predict_proba(X)[:, 1]
>>> roc_auc_score(y, y_score)
0.99
```

Otherwise, we can use the non-thresholded decision values

```
>>> roc_auc_score(y, clf.decision_function(X))
0.99
```

#### 3.4.4.15.2. Multi-class case

The `roc_auc_score` function can also be used in **multi-class
classification**. Two averaging strategies are currently supported: the
one-vs-one algorithm computes the average of the pairwise ROC AUC scores, and
the one-vs-rest algorithm computes the average of the ROC AUC scores for each
class against all other classes. In both cases, the predicted labels are
provided in an array with values from 0 to `n_classes`, and the scores
correspond to the probability estimates that a sample belongs to a particular
class. The OvO and OvR algorithms support weighting uniformly
(`average='macro'`) and by prevalence (`average='weighted'`).

One-vs-one Algorithm

Computes the average AUC of all possible pairwise
combinations of classes. [HT2001] defines a multiclass AUC metric weighted
uniformly:

\[\frac{1}{c(c-1)}\sum_{j=1}^{c}\sum_{k > j}^c (\text{AUC}(j | k) +
\text{AUC}(k | j))\]

where \(c\) is the number of classes and \(\text{AUC}(j | k)\) is the
AUC with class \(j\) as the positive class and class \(k\) as the
negative class. In general,
\(\text{AUC}(j | k) \neq \text{AUC}(k | j)\) in the multiclass
case. This algorithm is used by setting the keyword argument `multiclass`
to `'ovo'` and `average` to `'macro'`.

The [HT2001] multiclass AUC metric can be extended to be weighted by the
prevalence:

\[\frac{1}{c(c-1)}\sum_{j=1}^{c}\sum_{k > j}^c p(j \cup k)(
\text{AUC}(j | k) + \text{AUC}(k | j))\]

where \(c\) is the number of classes. This algorithm is used by setting
the keyword argument `multiclass` to `'ovo'` and `average` to
`'weighted'`. The `'weighted'` option returns a prevalence-weighted average
as described in [FC2009].

One-vs-rest Algorithm

Computes the AUC of each class against the rest
[PD2000]. The algorithm is functionally the same as the multilabel case. To
enable this algorithm set the keyword argument `multiclass` to `'ovr'`.
Additionally to `'macro'` [F2006] and `'weighted'` [F2001] averaging, OvR
supports `'micro'` averaging.

In applications where a high false positive rate is not tolerable the parameter
`max_fpr` of `roc_auc_score` can be used to summarize the ROC curve up
to the given limit.

The following figure shows the micro-averaged ROC curve and its corresponding
ROC-AUC score for a classifier aimed to distinguish the different species in
the Iris plants dataset:

#### 3.4.4.15.3. Multi-label case

In **multi-label classification**, the `roc_auc_score` function is
extended by averaging over the labels as above. In this case,
you should provide a `y_score` of shape `(n_samples, n_classes)`. Thus, when
using the probability estimates, one needs to select the probability of the
class with the greater label for each output.

```
>>> from sklearn.datasets import make_multilabel_classification
>>> from sklearn.multioutput import MultiOutputClassifier
>>> X, y = make_multilabel_classification(random_state=0)
>>> inner_clf = LogisticRegression()
>>> clf = MultiOutputClassifier(inner_clf).fit(X, y)
>>> y_score = np.transpose([y_pred[:, 1] for y_pred in clf.predict_proba(X)])
>>> roc_auc_score(y, y_score, average=None)
array([0.828, 0.851, 0.94, 0.87, 0.95])
```

And the decision values do not require such processing.

```
>>> from sklearn.linear_model import RidgeClassifierCV
>>> clf = RidgeClassifierCV().fit(X, y)
>>> y_score = clf.decision_function(X)
>>> roc_auc_score(y, y_score, average=None)
array([0.82, 0.85, 0.93, 0.87, 0.94])
```

Examples

* See Multiclass Receiver Operating Characteristic (ROC) for an example of
  using ROC to evaluate the quality of the output of a classifier.
* See Receiver Operating Characteristic (ROC) with cross validation for an
  example of using ROC to evaluate classifier output quality, using cross-validation.
* See Species distribution modeling
  for an example of using ROC to model species distribution.

References

[HT2001]
(1,2)

Hand, D.J. and Till, R.J., (2001). A simple generalisation
of the area under the ROC curve for multiple class classification problems.
Machine learning, 45(2), pp. 171-186.

[FC2009]

Ferri, Cèsar & Hernandez-Orallo, Jose & Modroiu, R. (2009).
An Experimental Comparison of Performance Measures for Classification.
Pattern Recognition Letters. 30. 27-38.

[PD2000]

Provost, F., Domingos, P. (2000). Well-trained PETs: Improving
probability estimation trees
(Section 6.2), CeDER Working Paper #IS-00-04, Stern School of Business,
New York University.

[F2006]

Fawcett, T., 2006. An introduction to ROC analysis.
Pattern Recognition Letters, 27(8), pp. 861-874.

[F2001]

Fawcett, T., 2001. Using rule sets to maximize
ROC performance
In Data Mining, 2001.
Proceedings IEEE International Conference, pp. 131-138.

### 3.4.4.16. Detection error tradeoff (DET)

The function `det_curve` computes the
detection error tradeoff curve (DET) curve [WikipediaDET2017].
Quoting Wikipedia:

> “A detection error tradeoff (DET) graph is a graphical plot of error rates
> for binary classification systems, plotting false reject rate vs. false
> accept rate. The x- and y-axes are scaled non-linearly by their standard
> normal deviates (or just by logarithmic transformation), yielding tradeoff
> curves that are more linear than ROC curves, and use most of the image area
> to highlight the differences of importance in the critical operating region.”

DET curves are a variation of receiver operating characteristic (ROC) curves
where False Negative Rate is plotted on the y-axis instead of True Positive
Rate.
DET curves are commonly plotted in normal deviate scale by transformation with
\(\phi^{-1}\) (with \(\phi\) being the cumulative distribution
function).
The resulting performance curves explicitly visualize the tradeoff of error
types for given classification algorithms.
See [Martin1997] for examples and further motivation.

This figure compares the ROC and DET curves of two example classifiers on the
same classification task:

Properties

* DET curves form a linear curve in normal deviate scale if the detection
  scores are normally (or close-to normally) distributed.
  It was shown by [Navratil2007] that the reverse is not necessarily true and
  even more general distributions are able to produce linear DET curves.
* The normal deviate scale transformation spreads out the points such that a
  comparatively larger space of plot is occupied.
  Therefore curves with similar classification performance might be easier to
  distinguish on a DET plot.
* With False Negative Rate being “inverse” to True Positive Rate the point
  of perfection for DET curves is the origin (in contrast to the top left
  corner for ROC curves).

Applications and limitations

DET curves are intuitive to read and hence allow quick visual assessment of a
classifier’s performance.
Additionally DET curves can be consulted for threshold analysis and operating
point selection.
This is particularly helpful if a comparison of error types is required.

On the other hand DET curves do not provide their metric as a single number.
Therefore for either automated evaluation or comparison to other
classification tasks metrics like the derived area under ROC curve might be
better suited.

Examples

* See Detection error tradeoff (DET) curve
  for an example comparison between receiver operating characteristic (ROC)
  curves and Detection error tradeoff (DET) curves.

References

[WikipediaDET2017]

Wikipedia contributors. Detection error tradeoff.
Wikipedia, The Free Encyclopedia. September 4, 2017, 23:33 UTC.
Available at: https://en.wikipedia.org/w/index.php?title=Detection_error_tradeoff&oldid=798982054.
Accessed February 19, 2018.

[Martin1997]

A. Martin, G. Doddington, T. Kamm, M. Ordowski, and M. Przybocki,
The DET Curve in Assessment of Detection Task Performance, NIST 1997.

[Navratil2007]

J. Navratil and D. Klusacek,
“On Linear DETs”,
2007 IEEE International Conference on Acoustics,
Speech and Signal Processing - ICASSP ‘07, Honolulu,
HI, 2007, pp. IV-229-IV-232.

### 3.4.4.17. Zero one loss

The `zero_one_loss` function computes the sum or the average of the 0-1
classification loss (\(L_{0-1}\)) over \(n_{\text{samples}}\). By
default, the function normalizes over the sample. To get the sum of the
\(L_{0-1}\), set `normalize` to `False`.

In multilabel classification, the `zero_one_loss` scores a subset as
one if its labels strictly match the predictions, and as a zero if there
are any errors. By default, the function returns the percentage of imperfectly
predicted subsets. To get the count of such subsets instead, set
`normalize` to `False`.

If \(\hat{y}_i\) is the predicted value of
the \(i\)-th sample and \(y_i\) is the corresponding true value,
then the 0-1 loss \(L_{0-1}\) is defined as:

\[L_{0-1}(y, \hat{y}) = \frac{1}{n_\text{samples}} \sum_{i=0}^{n_\text{samples}-1} 1(\hat{y}_i \not= y_i)\]

where \(1(x)\) is the indicator function. The zero-one
loss can also be computed as \(\text{zero-one loss} = 1 - \text{accuracy}\).

```
>>> from sklearn.metrics import zero_one_loss
>>> y_pred = [1, 2, 3, 4]
>>> y_true = [2, 2, 3, 4]
>>> zero_one_loss(y_true, y_pred)
0.25
>>> zero_one_loss(y_true, y_pred, normalize=False)
1.0
```

In the multilabel case with binary label indicators, where the first label
set [0,1] has an error:

```
>>> zero_one_loss(np.array([[0, 1], [1, 1]]), np.ones((2, 2)))
0.5

>>> zero_one_loss(np.array([[0, 1], [1, 1]]), np.ones((2, 2)),  normalize=False)
1.0
```

Examples

* See Recursive feature elimination with cross-validation
  for an example of zero one loss usage to perform recursive feature
  elimination with cross-validation.

### 3.4.4.18. Brier score loss

The `brier_score_loss` function computes the Brier score for binary and multiclass
probabilistic predictions and is equivalent to the mean squared error.
Quoting Wikipedia:

> “The Brier score is a strictly proper scoring rule that measures the accuracy of
> probabilistic predictions. […] [It] is applicable to tasks in which predictions
> must assign probabilities to a set of mutually exclusive discrete outcomes or
> classes.”

Let the true labels for a set of \(N\) data points be encoded as a 1-of-K binary
indicator matrix \(Y\), i.e., \(y_{i,k} = 1\) if sample \(i\) has
label \(k\) taken from a set of \(K\) labels. Let \(\hat{P}\) be a matrix
of probability estimates with elements \(\hat{p}_{i,k} \approx \operatorname{Pr}(y_{i,k} = 1)\).
Following the original definition by [Brier1950], the Brier score is given by:

\[BS(Y, \hat{P}) = \frac{1}{N}\sum_{i=0}^{N-1}\sum_{k=0}^{K-1}(y_{i,k} - \hat{p}_{i,k})^{2}\]

The Brier score lies in the interval \([0, 2]\) and the lower the value the
better the probability estimates are (the mean squared difference is smaller).
Actually, the Brier score is a strictly proper scoring rule, meaning that it
achieves the best score only when the estimated probabilities equal the
true ones.

Note that in the binary case, the Brier score is usually divided by two and
ranges between \([0,1]\). For binary targets \(y_i \in \{0, 1\}\) and
probability estimates \(\hat{p}_i \approx \operatorname{Pr}(y_i = 1)\)
for the positive class, the Brier score is then equal to:

\[BS(y, \hat{p}) = \frac{1}{N} \sum_{i=0}^{N - 1}(y_i - \hat{p}_i)^2\]

The `brier_score_loss` function computes the Brier score given the
ground-truth labels and predicted probabilities, as returned by an estimator’s
`predict_proba` method. The `scale_by_half` parameter controls which of the
two above definitions to follow.

```
>>> import numpy as np
>>> from sklearn.metrics import brier_score_loss
>>> y_true = np.array([0, 1, 1, 0])
>>> y_true_categorical = np.array(["spam", "ham", "ham", "spam"])
>>> y_prob = np.array([0.1, 0.9, 0.8, 0.4])
>>> brier_score_loss(y_true, y_prob)
0.055
>>> brier_score_loss(y_true, 1 - y_prob, pos_label=0)
0.055
>>> brier_score_loss(y_true_categorical, y_prob, pos_label="ham")
0.055
>>> brier_score_loss(
...    ["eggs", "ham", "spam"],
...    [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.2, 0.2, 0.6]],
...    labels=["eggs", "ham", "spam"],
... )
0.146
```

Note

As a strictly proper scoring rules for probabilistic predictions,
the Brier score assesses calibration (reliability) and
discriminative power (resolution) of a model, as well as the randomness of the data
(uncertainty) at the same time. This follows from the well-known Brier score
decomposition of Murphy [Murphy1973]. As it is not clear which term dominates,
the score is of limited use for assessing calibration alone (unless one computes
each term of the decomposition). A lower Brier loss, for instance, does not
necessarily mean a better calibrated model, it could also mean a worse calibrated
model with much more discriminatory power, e.g. using many more features.

Examples

* See Probability calibration of classifiers
  for an example of Brier score loss usage to perform probability
  calibration of classifiers.

References

[Brier1950]

G. Brier (1950).
“Verification of forecasts expressed in terms of probability”.
Monthly Weather Review 78(1), 1-3

[Murphy1973]

Allan H. Murphy (1973).
“A New Vector Partition of the Probability Score”
Journal of Applied Meteorology and Climatology, 12(4), 595-600

### 3.4.4.19. Class likelihood ratios

The `class_likelihood_ratios` function computes the positive and negative
likelihood ratios
\(LR_\pm\) for binary classes, which can be interpreted as the ratio of
post-test to pre-test odds as explained below. As a consequence, this metric is
invariant w.r.t. the class prevalence (the number of samples in the positive
class divided by the total number of samples) and **can be extrapolated between
populations regardless of any possible class imbalance.**

The \(LR_\pm\) metrics are therefore very useful in settings where the data
available to learn and evaluate a classifier is a study population with nearly
balanced classes, such as a case-control study, while the target application,
i.e. the general population, has very low prevalence.

The positive likelihood ratio \(LR_+\) is the probability of a classifier to
correctly predict that a sample belongs to the positive class divided by the
probability of predicting the positive class for a sample belonging to the
negative class:

\[LR_+ = \frac{\text{PR}(P+|T+)}{\text{PR}(P+|T-)}.\]

The notation here refers to predicted (\(P\)) or true (\(T\)) label and
the sign \(+\) and \(-\) refer to the positive and negative class,
respectively, e.g. \(P+\) stands for “predicted positive”.

Analogously, the negative likelihood ratio \(LR_-\) is the probability of a
sample of the positive class being classified as belonging to the negative class
divided by the probability of a sample of the negative class being correctly
classified:

\[LR_- = \frac{\text{PR}(P-|T+)}{\text{PR}(P-|T-)}.\]

For classifiers above chance \(LR_+\) above 1 **higher is better**, while
\(LR_-\) ranges from 0 to 1 and **lower is better**.
Values of \(LR_\pm\approx 1\) correspond to chance level.

Notice that probabilities differ from counts, for instance
\(\operatorname{PR}(P+|T+)\) is not equal to the number of true positive
counts `tp` (see the wikipedia page for
the actual formulas).

Examples

* Class Likelihood Ratios to measure classification performance

Interpretation across varying prevalence

Both class likelihood ratios are interpretable in terms of an odds ratio
(pre-test and post-tests):

\[\text{post-test odds} = \text{Likelihood ratio} \times \text{pre-test odds}.\]

Odds are in general related to probabilities via

\[\text{odds} = \frac{\text{probability}}{1 - \text{probability}},\]

or equivalently

\[\text{probability} = \frac{\text{odds}}{1 + \text{odds}}.\]

On a given population, the pre-test probability is given by the prevalence. By
converting odds to probabilities, the likelihood ratios can be translated into a
probability of truly belonging to either class before and after a classifier
prediction:

\[\text{post-test odds} = \text{Likelihood ratio} \times
\frac{\text{pre-test probability}}{1 - \text{pre-test probability}},\]

\[\text{post-test probability} = \frac{\text{post-test odds}}{1 + \text{post-test odds}}.\]

Mathematical divergences

The positive likelihood ratio (`LR+`) is undefined when \(fp=0\), meaning the
classifier does not misclassify any negative labels as positives. This condition can
either indicate a perfect identification of all the negative cases or, if there are
also no true positive predictions (\(tp=0\)), that the classifier does not predict
the positive class at all. In the first case, `LR+` can be interpreted as `np.inf`, in
the second case (for instance, with highly imbalanced data) it can be interpreted as
`np.nan`.

The negative likelihood ratio (`LR-`) is undefined when \(tn=0\). Such
divergence is invalid, as \(LR_- > 1.0\) would indicate an increase in the odds of
a sample belonging to the positive class after being classified as negative, as if the
act of classifying caused the positive condition. This includes the case of a
`DummyClassifier` that always predicts the positive class
(i.e. when \(tn=fn=0\)).

Both class likelihood ratios (`LR+ and LR-`) are undefined when \(tp=fn=0\), which
means that no samples of the positive class were present in the test set. This can
happen when cross-validating on highly imbalanced data and also leads to a division by
zero.

If a division by zero occurs and `raise_warning` is set to `True` (default),
`class_likelihood_ratios` raises an `UndefinedMetricWarning` and returns
`np.nan` by default to avoid pollution when averaging over cross-validation folds.
Users can set return values in case of a division by zero with the
`replace_undefined_by` param.

For a worked-out demonstration of the `class_likelihood_ratios` function,
see the example below.

References

* Wikipedia entry for Likelihood ratios in diagnostic testing
* Brenner, H., & Gefeller, O. (1997).
  Variation of sensitivity, specificity, likelihood ratios and predictive
  values with disease prevalence. Statistics in medicine, 16(9), 981-991.

### 3.4.4.20. D² score for classification

The D² score computes the fraction of deviance explained.
It is a generalization of R², where the squared error is generalized and replaced
by a classification deviance of choice \(\text{dev}(y, \hat{y})\)
(e.g., Log loss, Brier score,). D² is a form of a *skill score*.
It is calculated as

\[D^2(y, \hat{y}) = 1 - \frac{\text{dev}(y, \hat{y})}{\text{dev}(y, y_{\text{null}})} \,.\]

Where \(y_{\text{null}}\) is the optimal prediction of an intercept-only model
(e.g., the per-class proportion of `y_true` in the case of the Log loss and Brier score).

Like R², the best possible score is 1.0 and it can be negative (because the
model can be arbitrarily worse). A constant model that always predicts
\(y_{\text{null}}\), disregarding the input features, would get a D² score
of 0.0.

D2 log loss score

The `d2_log_loss_score` function implements the special case
of D² with the log loss, see Log loss, i.e.:

\[\text{dev}(y, \hat{y}) = \text{log_loss}(y, \hat{y}).\]

Here are some usage examples of the `d2_log_loss_score` function:

```
>>> from sklearn.metrics import d2_log_loss_score
>>> y_true = [1, 1, 2, 3]
>>> y_proba = [
...    [0.5, 0.25, 0.25],
...    [0.5, 0.25, 0.25],
...    [0.5, 0.25, 0.25],
...    [0.5, 0.25, 0.25],
... ]
>>> d2_log_loss_score(y_true, y_proba)
0.0
>>> y_true = [1, 2, 3]
>>> y_proba = [
...     [0.98, 0.01, 0.01],
...     [0.01, 0.98, 0.01],
...     [0.01, 0.01, 0.98],
... ]
>>> d2_log_loss_score(y_true, y_proba)
0.981
>>> y_true = [1, 2, 3]
>>> y_proba = [
...     [0.1, 0.6, 0.3],
...     [0.1, 0.6, 0.3],
...     [0.4, 0.5, 0.1],
... ]
>>> d2_log_loss_score(y_true, y_proba)
-0.552
```

D2 Brier score

The `d2_brier_score` function implements the special case
of D² with the Brier score, see Brier score loss, i.e.:

\[\text{dev}(y, \hat{y}) = \text{brier_score_loss}(y, \hat{y}).\]

This is also referred to as the Brier Skill Score (BSS) and scaled Brier score.

Here are some usage examples of the `d2_brier_score` function:

```
>>> from sklearn.metrics import d2_brier_score
>>> y_true = [1, 1, 2, 3]
>>> y_pred = [
...    [0.5, 0.25, 0.25],
...    [0.5, 0.25, 0.25],
...    [0.5, 0.25, 0.25],
...    [0.5, 0.25, 0.25],
... ]
>>> d2_brier_score(y_true, y_pred)
0.0
>>> y_true = [1, 2, 3]
>>> y_pred = [
...    [0.98, 0.01, 0.01],
...    [0.01, 0.98, 0.01],
...    [0.01, 0.01, 0.98],
... ]
>>> d2_brier_score(y_true, y_pred)
0.9991
>>> y_true = [1, 2, 3]
>>> y_pred = [
...    [0.1, 0.6, 0.3],
...    [0.1, 0.6, 0.3],
...    [0.4, 0.5, 0.1],
... ]
>>> d2_brier_score(y_true, y_pred)
-0.370...
```