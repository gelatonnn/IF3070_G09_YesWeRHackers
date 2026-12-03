import pickle


_LEGACY_MODEL_MODULES = {
    "src.knn": "src.classification.knn",
    "src.logistic": "src.classification.logistic",
    "src.naive_bayes": "src.classification.naive_bayes",
    "src.tree": "src.classification.tree",
    "src.linear": "src.regression.linear",
    "src.structured": "src.regression.structured",
}


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(_LEGACY_MODEL_MODULES.get(module, module), name)


def load_model(source):
    """Load a trusted model, including models saved before the layout changed."""
    return _ModelUnpickler(source).load()
