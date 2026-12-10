# fitfleet

--8<-- "README.md:intro"

Every configuration is scored on the **same folds**, preprocessing is refitted **inside each split**, the data sits
in **shared memory** for the worker processes, every stage of the run is **logged**, and the reports are ready to
hand in. The point is a fair, transparent and reproducible comparison of the models you choose.

```
pip install fitfleet
```

```python
from fitfleet import Classification, FilteringCriteriaClassification

with Classification() as run:
    run.set(X, y, [RandomForestClassifier(), SVC()])
    run.features.standard_scaler()
    run.k_folds(5)
    best = run.filter_by(FilteringCriteriaClassification.accuracy)
```

## Where to go next

| If you want to | Read |
|---|---|
| install it and run a first experiment | [Getting started](guide/getting-started.md) |
| use a table with text, categories, dates or gaps | [Mixed data](guide/mixed-data.md) |
| keep a patient's or customer's rows together | [Groups](guide/groups.md) |
| validate on data that has an order in time | [Time series](guide/time-series.md) |
| search a large grid faster | [Search](guide/search.md) |
| rank by ROC AUC, MCC or your own metric | [Rank by any metric](guide/metrics.md) |
| know whether #1 is really better than #2 | [Is #1 really better?](guide/tied-with-best.md) |
| see what the reports look like | [Sample reports](samples.md) |
| predict with the model you picked | [Use a trained model](guide/saved-models.md) |
| look up a method or argument | [API reference](reference/runs.md) |
