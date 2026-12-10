"""Run many scikit-learn models x feature subsets x hyper-parameters in parallel and keep the best."""
from fitfleet.classification import Classification
from fitfleet.distributions import integers, loguniform, uniform
from fitfleet.feature_research import FeatureResearch
from fitfleet.metrics import Metric
from fitfleet.model import SavedModel, load
from fitfleet.regression import Regression
from fitfleet.train_data import SaveSettings
from fitfleet.tracking import ExecutionLog, ExecutionTracker
from fitfleet.utils import (FilteringCriteriaClassification, FilteringCriteriaRegression, ReportFormat, Sound,
                            ValidationType)

__version__ = "0.5.0"

__all__ = ["Classification", "Regression", "FeatureResearch", "Metric", "FilteringCriteriaClassification", "FilteringCriteriaRegression",
           "ValidationType", "ReportFormat", "SaveSettings", "Sound", "SavedModel", "load", "ExecutionTracker", "ExecutionLog",
           "uniform", "loguniform", "integers"]
