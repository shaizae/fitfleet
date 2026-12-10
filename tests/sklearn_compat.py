"""scikit-learn version differences the tests have to work around.

LogisticRegression's regularization strength is ``alpha`` (= 1/C, the same model) from scikit-learn
1.10. ``C`` is deprecated there, with a FutureWarning on every fit, and is removed in 1.14. fitfleet
supports scikit-learn >= 1.6, which has only ``C``, so a test grid uses the name the installed
version has.
"""
from sklearn.linear_model import LogisticRegression

LOGISTIC_STRENGTH = "alpha" if "alpha" in LogisticRegression().get_params() else "C"


def logistic_strength(*c_values) -> dict:
    """The grid entry that tries these C values on LogisticRegression: {"C": c_values} before
    scikit-learn 1.10, {"alpha": 1/C for each} from 1.10. Any other model with a parameter of that
    name (SVC's C, Ridge's alpha) gets the values too."""
    if LOGISTIC_STRENGTH == "alpha":
        return {"alpha": [1 / c for c in c_values]}
    return {"C": list(c_values)}
