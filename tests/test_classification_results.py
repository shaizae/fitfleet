import numpy as np
import pytest

from fitfleet.results.classification import ClassificationResults
from fitfleet.utils import ValidationType


# ---------------------------------------------------------------------------
# metrics, prediction, reports and plots
# ---------------------------------------------------------------------------
def fitted(n_classes: int) -> ClassificationResults:
    """LogisticRegression fitted on separable data, evaluated on held-out rows."""
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    X, y = make_classification(n_samples=120, n_features=4, n_informative=3, n_redundant=0,
                               n_classes=n_classes, n_clusters_per_class=1, random_state=0)
    model = LogisticRegression(max_iter=500).fit(X[:80], y[:80])
    r = ClassificationResults(model)
    r.evaluate(y[80:], model.predict(X[80:]), model.predict_proba(X[80:]))
    r.validation = ValidationType.train_test_split
    return r


class TestEvaluate:
    def test_known_metric_values(self):
        r = ClassificationResults(None)
        r.evaluate(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
        assert r.accuracy == pytest.approx(0.75)
        assert r.precision == pytest.approx((1 + 2 / 3) / 2)  # weighted by support 2/2
        assert r.recall == pytest.approx((0.5 + 1) / 2)
        assert r.f1 == pytest.approx((2 / 3 + 0.8) / 2)

    def test_stores_predictions(self):
        r = ClassificationResults(None)
        proba = np.array([[0.9, 0.1], [0.2, 0.8]])
        r.evaluate(np.array([0, 1]), np.array([0, 1]), proba)
        np.testing.assert_array_equal(r._pred_test, [0, 1])
        np.testing.assert_array_equal(r.target_test, [0, 1])
        assert r._predict_score is proba

    def test_class_never_predicted_gives_zero_without_warning(self):
        import warnings
        r = ClassificationResults(None)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r.evaluate(np.array([0, 1, 1]), np.array([0, 0, 0]))
        # class 0: precision 1/3, support 1; class 1: never predicted -> 0, support 2
        assert r.precision == pytest.approx((1 / 3 * 1 + 0 * 2) / 3)


    def test_fitted_model_with_probabilities(self):
        r = fitted(3)
        assert r.accuracy > 0.8
        assert r._predict_score.shape == (40, 3)
        np.testing.assert_allclose(r._predict_score.sum(axis=1), 1)


class TestReports:
    def test_report_lines_contain_all_metrics(self):
        text = "\n".join(fitted(2).report_lines())
        for label in ("Accuracy", "Precision", "Recall", "F1 Score", "train_test_split", "LogisticRegression"):
            assert label in text

    def test_report_matrix_is_per_class_report(self):
        matrix = fitted(3).report_matrix()
        assert "precision" in matrix and "support" in matrix
        assert all(str(c) in matrix for c in (0, 1, 2))

    def test_str_combines_lines_and_matrix(self):
        r = fitted(2)
        assert str(r).startswith("Classification Report - LogisticRegression")
        assert r.report_matrix() in str(r)


class TestSaveReport:
    def test_without_prediction_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No predictions available"):
            ClassificationResults(None).save_report(str(tmp_path))[0]

    def test_creates_pdf_without_probabilities(self, tmp_path):
        # the with-probabilities report is covered by test_visualization.py::test_per_model_pdf_includes_its_plots
        r = fitted(3)
        r._predict_score = None  # report without the ROC section
        r.save_report(str(tmp_path))[0]
        pdfs = list(tmp_path.glob("report_LogisticRegression_*.pdf"))
        assert len(pdfs) == 1 and pdfs[0].stat().st_size > 1000
