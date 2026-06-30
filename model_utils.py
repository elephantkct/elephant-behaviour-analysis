# Compatibility shim: the trained model was pickled with module path 'model_utils'.
# joblib deserialization requires this module to exist at the root level.
from utils.model_utils import FoldBaggedModel  # noqa: F401
