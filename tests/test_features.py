
import numpy as np
import pandas as pd
import pytest
from pandas import Index

from fitfleet.features import Features


def small_features() -> tuple[Features, pd.DataFrame]:
    features = Features()

    data = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [4, 5, 6]
    })

    features.load_new_data(data)
    return features, data


def test_load_new_data():
    features, data = small_features()

    assert np.array_equal(features.data, data.values)
    assert np.array_equal(features.columns, data.columns)
    assert isinstance(features.data, np.ndarray)
    assert isinstance(features.columns, Index)
    assert isinstance(features.columns[0], str)


def test_overwrite_existing_data():
    features = Features()

    first = pd.DataFrame({"a": [1, 2]})
    second = pd.DataFrame({"b": [3, 4]})

    features.load_new_data(first)
    features.load_new_data(second)

    assert np.array_equal(features.data, second.values)
    assert list(features.columns) == ["b"]


def test_pop_feature():
    features = Features()
    data = pd.DataFrame({"feature1": list(range(1, 50)), "feature2": list(range(20, 69)), })
    features.load_new_data(data)
    popped = features.pop_index([1, 6, 9, 7, 15])
    expected_popped = data.loc[[1, 6, 9, 7, 15]].values
    np.testing.assert_array_equal(popped, expected_popped)
    expected_remaining = data.drop([1, 6, 9, 7, 15])
    np.testing.assert_array_equal(features.data, expected_remaining.values)
    np.testing.assert_array_equal(features.raw_data, expected_remaining.values)



def test_pop_index_keeps_one_array_for_a_numeric_table():
    """A numeric table with no steps stores data and raw_data as one array: popping rows must
    not turn it into two copies (twice the memory)."""
    features = Features()
    data = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0, 40.0)})
    features.load_new_data(data)
    assert features.data is features.raw_data
    popped = features.pop_index([0, 5])
    np.testing.assert_array_equal(popped, data.loc[[0, 5]].values)
    assert features.data is features.raw_data
    np.testing.assert_array_equal(features.data, data.drop([0, 5]).values)


def test_pop_index_on_a_mixed_table():
    from fitfleet.schema import ColumnSchema
    data = pd.DataFrame({"n": np.arange(30.0), "c": ["x", "y", "z"] * 10})
    features = Features()
    features.load_new_data(data, ColumnSchema.infer(data))
    before = features.data.copy()
    popped = features.pop_index([2, 7])
    np.testing.assert_array_equal(popped, before[[2, 7]])
    np.testing.assert_array_equal(features.data, np.delete(before, [2, 7], axis=0))
    assert features.data is features.raw_data


def test_pop_index_after_a_scaler_pops_both_arrays():
    features = Features()
    data = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0, 40.0) ** 2})
    features.load_new_data(data)
    features.standard_scaler()
    scaled = features.data.copy()
    assert features.data is not features.raw_data
    features.pop_index([3, 4])
    np.testing.assert_array_equal(features.data, np.delete(scaled, [3, 4], axis=0))
    np.testing.assert_array_equal(features.raw_data, data.drop([3, 4]).values)


def test_standard_scaler(features_with_data):
    features_with_data.standard_scaler()
    np.testing.assert_allclose(features_with_data.data.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(features_with_data.data.std(axis=0), 1.0, atol=1e-10)


def test_with_mean_false_preserves_original_mean(features_with_data):
    original_means = features_with_data.data.mean(axis=0)
    original_stds = features_with_data.data.std(axis=0)
    features_with_data.standard_scaler(with_mean=False, with_std=True)
    scaled_means = features_with_data.data.mean(axis=0)
    # mean is NOT subtracted: it is only divided by the std along with the data
    assert not np.allclose(scaled_means, 0.0)
    np.testing.assert_allclose(scaled_means, original_means / original_stds)
    # but unit std still holds
    np.testing.assert_allclose(features_with_data.data.std(axis=0), 1.0, atol=1e-10)


def test_update_data_replaces_data_and_resets_preprocessing():
    features, _ = small_features()
    features.standard_scaler()
    new = np.array([[9.0, 8.0], [7.0, 6.0], [5.0, 4.0]])
    features.update_data(new)
    np.testing.assert_array_equal(features.data, new)
    np.testing.assert_array_equal(features.raw_data, new)
    assert features.preprocessing == []


# -------------------------
# preprocessing is recorded so training can refit it per split
# -------------------------

def test_raw_data_is_kept_after_scaling(features_with_data):
    raw = features_with_data.data.copy()
    features_with_data.standard_scaler()
    features_with_data.min_max_scaler()
    np.testing.assert_array_equal(features_with_data.raw_data, raw)


def test_preprocessing_records_steps_in_order(features_with_data):
    features_with_data.standard_scaler(with_mean=False)
    features_with_data.polynomial_features(degree=2)
    steps = features_with_data.preprocessing
    assert [type(s).__name__ for s in steps] == ["StandardScaler", "PolynomialFeatures"]
    assert steps[0].with_mean is False and steps[1].degree == 2


def test_preprocessing_returns_unfitted_copies(features_with_data):
    features_with_data.standard_scaler()
    first, second = features_with_data.preprocessing[0], features_with_data.preprocessing[0]
    assert first is not second
    assert not hasattr(first, "mean_")


def test_replaying_steps_on_raw_data_reproduces_data(features_with_data):
    features_with_data.min_max_scaler()
    features_with_data.polynomial_features(degree=2)
    x = features_with_data.raw_data
    for step in features_with_data.preprocessing:
        x = step.fit_transform(x)
    np.testing.assert_allclose(x, features_with_data.data)


def test_polynomial_features_adds_columns(features_with_data):
    features_with_data.polynomial_features(degree=2, include_bias=False)
    assert features_with_data.data.shape == (150, 14)  # 4 + 4 squares + 6 pairs


def test_load_new_data_resets_preprocessing(features_with_data):
    features_with_data.standard_scaler()
    features_with_data.load_new_data(pd.DataFrame({"a": [1.0, 2.0]}))
    assert features_with_data.preprocessing == []


@pytest.mark.parametrize("bounds", [(0, 1), (-1, 2)])
def test_min_max_scaler(features_with_data, bounds):
    features_with_data.min_max_scaler(*bounds)
    assert (features_with_data.data.min(), features_with_data.data.max()) == bounds


def test_min_max_scaler_rejects_reversed_bounds(features_with_data):
    with pytest.raises(ValueError, match="min_val must be less than max_val"):
        features_with_data.min_max_scaler(3, 1)


@pytest.mark.parametrize("new", [np.ones((2, 2)), np.ones((3, 1)), np.ones((3, 2, 2))],
                         ids=["rows", "columns", "extra-dimension"])
def test_update_data_rejects_another_shape_and_keeps_data(new):
    features, _ = small_features()
    original = features.data.copy()
    with pytest.raises(ValueError, match="new data must have same shape as existing data"):
        features.update_data(new)
    np.testing.assert_array_equal(features.data, original)


def test_features_index_is_every_column_until_subsets_are_chosen():
    features = Features()
    features.load_new_data(pd.DataFrame(np.random.default_rng(0).random((10, 2)), columns=["a", "b"]))
    assert features.all_features and features.features_index == [[0, 1]]
    features.polynomial_features(2)  # adds columns after loading: they count too
    assert features.features_index == [[0, 1, 2, 3, 4]]
    features.features_index = [[0], [1, 2]]
    assert not features.all_features and features.features_index == [[0], [1, 2]]
    features.features_index = None
    assert features.all_features and features.features_index == [[0, 1, 2, 3, 4]]
    features.features_index = [[0]]
    features.load_new_data(pd.DataFrame({"a": [1.0, 2.0]}))  # a new table: old subsets don't apply
    assert features.all_features and features.features_index == [[0]]


def test_choosing_subsets_then_greedy_search_goes_back_to_every_column():
    from sklearn.linear_model import LinearRegression
    from fitfleet.regression import Regression
    run = Regression()
    run.forward_selection()  # before set(): set() clears it, as always
    run.set(np.random.default_rng(0).random((20, 3)), np.arange(20.0), [LinearRegression()])
    run.brute_force_features()
    assert not run.features.all_features and len(run.features.features_index) == 7
    run.backward_elimination()
    assert run.features.all_features
