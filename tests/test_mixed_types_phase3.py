"""Free-text columns, polars input, LightGBM / XGBoost on mixed data, encoding as a search dimension."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression

from fitfleet.classification import Classification
from fitfleet.encoding import build_encoder
from fitfleet.feature_research import FeatureResearch
from fitfleet.model import load
from fitfleet.train_data import SaveSettings
from fitfleet.schema import ColumnKind, ColumnSchema, looks_like_text
from fitfleet.utils import FilteringCriteriaClassification
from sklearn_compat import logistic_strength

GOOD = ["great product works perfectly", "love it excellent quality", "fantastic value very happy",
        "works great highly recommend", "excellent build quality love it"]
BAD = ["broke after one day", "terrible quality do not buy", "stopped working very disappointed",
       "waste of money broke fast", "awful product returned it"]


def reviews(n=300, seed=0):
    """Classification from a free-text review (the signal), a category and a noisy number."""
    r = np.random.default_rng(seed)
    good = r.random(n) < 0.5
    text = [f"{r.choice(GOOD if g else BAD)} {r.choice(['honestly', 'overall', 'so far', 'really'])} #{i}"
            for i, g in enumerate(good)]
    flip = r.random(n) < 0.05
    label = np.where(good ^ flip, "positive", "negative")
    X = pd.DataFrame({"review": text, "store": r.choice(["web", "shop"], n), "price": r.normal(20, 5, n)})
    X.loc[r.random(n) < 0.05, "review"] = None
    return X, pd.Series(label)


# ---------------------------------------------------------------- text
def test_free_text_is_detected_and_embedded():
    X, _ = reviews()
    assert looks_like_text(X["review"]) and not looks_like_text(X["store"])
    s = ColumnSchema.infer(X)
    assert s.kinds == [ColumnKind.text, ColumnKind.categorical, ColumnKind.numeric]
    assert s.missing == []  # a missing review is an empty text, not NaN
    width = s.width(0)
    assert 2 <= width <= 30 and s.n_matrix == width + 2
    assert s.matrix_index([1, 2]) == [width, width + 1]
    assert s.matrix_names([0])[:2] == ["review_text0", "review_text1"]
    out = s.encode(X)
    assert out.shape == (len(X), s.n_matrix) and np.isfinite(out[:, :width]).all()


def test_text_can_be_declared_and_short_text_is_categorical():
    X = pd.DataFrame({"name": ["red shoe", "blue shoe", "red hat"] * 10})
    assert ColumnSchema.infer(X).kinds == [ColumnKind.categorical]  # few words, few values
    assert ColumnSchema.infer(X, text=["name"]).kinds == [ColumnKind.text]


def test_encoder_positions_follow_the_text_width():
    X, _ = reviews()
    s = ColumnSchema.infer(X)
    w = s.width(0)
    enc, _ = build_encoder(s, [0, 1], LogisticRegression(), [])
    parts = {name: cols for name, _, cols in enc.transformers}
    assert parts["text"] == list(range(w)) and parts["categorical_onehot"] == [w]
    enc, _ = build_encoder(s, [1, 2], LogisticRegression(), [])
    assert {name: cols for name, _, cols in enc.transformers} == {"categorical_onehot": [0], "numeric": [1]}


@pytest.mark.parametrize("model", [LogisticRegression(max_iter=1000), RandomForestClassifier(100, random_state=0)])
def test_models_learn_from_text(model):
    X, y = reviews()
    with Classification() as cls:
        cls.random_state = 0
        cls.set(X, y, [model])
        cls.features.standard_scaler()
        result, = cls.k_folds(3)
    assert result.accuracy > 0.85, result.accuracy


def test_text_is_one_column_for_feature_search_and_saved_models(tmp_path):
    X, y = reviews()
    with Classification() as cls:
        cls.random_state = 0
        cls.set(X, y, [LogisticRegression(max_iter=1000)])
        cls.brute_force_features()
        assert len(cls.features.features_index) == 2 ** 3 - 1
        results = cls.k_folds(3)
        best = max(results, key=lambda r: (r.accuracy, -len(r.features_index)))
        assert 0 in best.features_index  # the review
        assert cls.experiment_report().leaderboard.iloc[0]["features"].startswith("review")
        path = cls.filter_by(FilteringCriteriaClassification.accuracy)[0].save_model(tmp_path)
    model = load(path)
    new = pd.DataFrame({"review": ["excellent quality love it", "broke after a day, awful", None],
                        "store": ["web", "outlet", None], "price": [20.0, None, 15.0]})
    assert list(model.predict(new)[:2]) == ["positive", "negative"]


def test_feature_selection_scores_text_as_one_column():
    X, y = reviews(400)
    with Classification() as cls:
        cls.random_state = 0
        cls.set(X[["review", "price"]], y, [LogisticRegression(max_iter=1000)])
        cls.feature_selection(f_classif, [1, 2])
        assert [list(i) for i in cls.features.features_index] == [[0], [0, 1]]
    with Classification() as cls:
        cls.random_state = 0
        cls.set(X, y, [LogisticRegression(max_iter=1000)])
        cls.feature_selection(mutual_info_classif, [1])
        assert [list(i) for i in cls.features.features_index] == [[0]]


def test_text_columns_are_not_dropped_as_ids():
    X, y = reviews()
    with Classification() as cls:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no "id-like" warning
            cls.set(X, y, [LogisticRegression()])
        assert "review" in list(cls.features.columns)


# ---------------------------------------------------------------- encoding as a search dimension
def test_encoding_is_searched_like_a_hyper_parameter():
    X, y = reviews()
    X = X.drop(columns="review").assign(city=np.random.default_rng(1).choice([f"c{i}" for i in range(50)], len(X)))
    with Classification() as cls:
        cls.random_state = 0
        cls.set(X, y, [LogisticRegression(max_iter=500), RandomForestClassifier(30, random_state=0)])
        cls.set_hyper_parameters({"categorical_encoding": ["onehot", "target"], **logistic_strength(1.0)})
        results = cls.k_folds(3)
        assert len(results) == 4  # 2 models x 2 encodings
        assert sorted(r.params["categorical_encoding"] for r in results) == ["onehot", "onehot", "target", "target"]
        board = cls.experiment_report(all_params=False).leaderboard
        assert board["params"].str.contains("categorical_encoding").all()
        target_lr = next(r for r in results if r.name == "LogisticRegression"
                         and r.params["categorical_encoding"] == "target")
        fitted, = cls.refit([target_lr])
        assert "categorical_target" in fitted.model.named_steps["encode"].named_transformers_
    with pytest.raises(ValueError, match="categorical_encoding values"):
        cls.set_hyper_parameters({"categorical_encoding": ["bogus"]})


def test_encoding_search_needs_a_mixed_table():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 2)), columns=["a", "b"])
    y = pd.Series((X["a"] > 0).astype(int))
    with Classification() as cls:
        cls.set(X, y, [LogisticRegression()])
        cls.set_hyper_parameters({"categorical_encoding": ["onehot"]})
        with pytest.raises(ValueError, match="purely numeric"):
            cls.k_folds(3)


# ---------------------------------------------------------------- polars, LightGBM, XGBoost
def test_polars_input():
    pl = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    X, y = reviews()
    with Classification() as cls:
        cls.random_state = 0
        cls.set(pl.from_pandas(X), pl.from_pandas(y), [RandomForestClassifier(30, random_state=0)])
        result, = cls.k_folds(3)
        model = cls.filter_by(FilteringCriteriaClassification.accuracy)[0].to_model()
    assert result.accuracy > 0.8
    assert len(model.predict(pl.from_pandas(X.head(3)))) == 3
    research = FeatureResearch(pl.from_pandas(X.drop(columns="review")), pl.from_pandas(y))
    assert "store" in research.mutual_information().index


@pytest.mark.parametrize("module, name", [("lightgbm", "LGBMClassifier"), ("xgboost", "XGBClassifier")])
def test_gradient_boosting_libraries_on_mixed_data(module, name):
    lib = pytest.importorskip(module)
    X, y = reviews()
    X = X.drop(columns="review").assign(tier=np.where(y == "positive", "gold", "basic"))
    X.loc[::7, "tier"] = None
    model = getattr(lib, name)(n_estimators=30, **({"verbose": -1} if module == "lightgbm" else {}))
    enc, _ = build_encoder(ColumnSchema.infer(X), None, model, [])
    assert enc.transformers[0][1] == "passthrough"  # codes and NaN as they are: both take NaN
    with Classification() as cls:
        cls.set(X, y, [model])
        result, = cls.k_folds(3)
    assert result.accuracy > 0.8


# ---------------------------------------------------------------- schema bookkeeping
def test_matrix_index_is_cached_and_matches_the_widths():
    X, _ = reviews()
    schema = ColumnSchema.infer(X)
    widths = [schema.width(i) for i in range(len(schema.columns))]
    starts = np.cumsum([0] + widths)
    assert schema.n_matrix == starts[-1]
    for i in range(len(schema.columns)):
        assert schema.matrix_index([i]) == list(range(starts[i], starts[i + 1]))
    assert schema.matrix_index() == list(range(starts[-1]))
    import dataclasses
    # the cache is not a field: equality, repr and dataclasses.replace ignore it
    assert "_matrix_starts" in schema.__dict__
    assert "_matrix_starts" not in {f.name for f in dataclasses.fields(schema)}
    assert "_matrix_starts" not in repr(schema)


def test_schema_pickled_before_the_cache_still_works():
    import pickle
    X, _ = reviews()
    schema = ColumnSchema.infer(X)
    expected = schema.encode(X)
    state = pickle.loads(pickle.dumps(schema))
    state.__dict__.pop("_matrix_starts", None)  # what an older saved model holds
    np.testing.assert_array_equal(state.encode(X), expected)


def test_training_tasks_do_not_carry_the_text_embedding(monkeypatch):
    """Workers need only the widths of text columns; the fitted TF-IDF + SVD is megabytes per batch of tasks."""
    X, y = reviews()
    full = ColumnSchema.infer(X)
    light = full.for_training()
    assert light.text_embeddings == {} and full.text_embeddings  # the original keeps its embedding
    assert [light.width(i) for i in range(3)] == [full.width(i) for i in range(3)]
    assert light.matrix_index() == full.matrix_index() and light.matrix_names() == full.matrix_names()
    no_text = ColumnSchema.infer(X[["store", "price"]])
    assert no_text.for_training() is no_text

    sent = []
    run_tasks = Classification._run
    monkeypatch.setattr(Classification, "_run", lambda self, func, tasks, desc: (
        sent.extend(tasks), run_tasks(self, func, tasks, desc))[1])
    with Classification() as cls:
        cls.set(X, y, [LogisticRegression(max_iter=1000)])
        result, = cls.k_folds(3)
        assert sent and all(td.schema.text_embeddings == {} for td in sent)
        assert result.schema.text_embeddings  # the result can still encode new rows


@pytest.mark.parametrize("method", ["k_folds", "train_test_split", "time_series_split"])
def test_a_model_saved_while_training_can_read_new_text(tmp_path, method):
    X, y = reviews()
    with Classification() as cls:
        cls.random_state = 0
        cls.set(X, y, [LogisticRegression(max_iter=1000)])
        result, = getattr(cls, method)(save=SaveSettings(tmp_path, report_format=None))
    assert result.save_errors == []
    new = pd.DataFrame({"review": ["excellent quality love it", "broke after a day, awful"],
                        "store": ["web", "shop"], "price": [20.0, 15.0]})
    assert list(load(result.saved_files[0]).predict(new)) == ["positive", "negative"]


def test_text_detection_on_a_large_column_reads_a_sample():
    r = np.random.default_rng(0)
    words = ["red", "blue", "green", "small", "large", "fast", "slow", "new"]
    sentences = pd.Series([" ".join(r.choice(words, 5)) + f" {i}" for i in range(50_000)])
    codes = pd.Series(r.choice(["a", "b", "c"], 50_000))
    assert looks_like_text(sentences)
    assert not looks_like_text(codes)
