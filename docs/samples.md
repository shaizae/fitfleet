# Sample reports

Reports fitfleet wrote for runs on scikit-learn's bundled datasets. Open one in the browser to see what a run
gives you. They are rebuilt with `python docs/samples/make_samples.py`.

| Report | The run |
|---|---|
| [Multiclass experiment](samples/multiclass_experiment.pdf) | iris: 4 classifiers x a hyper-parameter grid, 5-fold CV |
| [Binary experiment](samples/binary_experiment.pdf) | breast cancer: 3 classifiers x SelectKBest subsets x grid, 5-fold CV |
| [Binary best model](samples/binary_best_model.pdf) | the per-model report of the refitted best binary classifier |
| [Regression experiment](samples/regression_experiment.pdf) | diabetes: 3 regressors x grid, 5-fold CV |
| [Regression best model](samples/regression_best_model.pdf) | the per-model report of the refitted best regressor |

An experiment report ranks every configuration the run trained; a per-model report goes into one of them.
Both can also be written as one interactive HTML file: see [Plots and reports](guide/reports.md).
