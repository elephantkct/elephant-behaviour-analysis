"""
utils/model_utils.py
Shared model class required for joblib deserialization of the trained ensemble.
This file must be importable wherever joblib.load() is called on the model.
"""

from __future__ import annotations
import numpy as np


def _patch_lr_compat(pipeline) -> None:
    """
    Add missing sklearn attributes to LogisticRegression objects after joblib load.

    sklearn 1.8.0 removed 'multi_class' from the fitted LR object.
    Older sklearn versions (< 1.8) still access self.multi_class in predict_proba,
    causing AttributeError when loading a model trained with 1.8.0 into an older env.
    Setting multi_class='auto' restores the expected attribute without changing behaviour.
    """
    for _, estimator in getattr(pipeline, 'steps', []):
        if type(estimator).__name__ == 'LogisticRegression':
            if not hasattr(estimator, 'multi_class'):
                estimator.multi_class = 'auto'


class FoldBaggedModel:
    """
    Ensemble of N sklearn models trained on different GroupKFold folds.
    Averages softmax probabilities from all fold models at inference time.
    Compatible with sklearn predict/predict_proba interface.
    """

    def __init__(self, fold_models: list, fold_f1s: list, classes_: np.ndarray):
        self.fold_models_ = fold_models
        self.fold_f1s_    = list(fold_f1s)
        self.classes_     = classes_
        best_idx          = int(np.argmax(fold_f1s)) if fold_f1s else 0
        self._best_fold   = fold_models[best_idx]
        self.named_steps  = getattr(self._best_fold, "named_steps", {})

    def predict_proba(self, X) -> np.ndarray:
        for m in self.fold_models_:
            _patch_lr_compat(m)
        probs = np.array([m.predict_proba(X) for m in self.fold_models_])
        return np.mean(probs, axis=0)

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def __repr__(self):
        return (f"FoldBaggedModel(n_folds={len(self.fold_models_)}, "
                f"mean_cv_f1={np.mean(self.fold_f1s_):.3f})")
