"""Construction and fitting of the TabPFN surrogate shared by the TabPFN PB2 variants."""
import numpy as np
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

# The checkpoint is always named explicitly, so upgrading the tabpfn package cannot silently swap
# the surrogate. "v3.5" is TabPFN-3.5 (tabpfn-v3.5-20260909.safetensors, tabpfn>=9); its weights are
# gated and need a PriorLabs token (TABPFN_TOKEN, ~/.cache/tabpfn/auth_token or ~/.tabpfn/token).
DEFAULT_TABPFN_VERSION = "v3.5"


def make_tabpfn_regressor(tabpfn_kwargs=None):
    """Builds the TabPFN surrogate.

    `model_version` (e.g. "v3.5", "v2") picks the checkpoint; all other keys override the
    constructor defaults of that version.
    """
    kwargs = {"random_state": 42, **(tabpfn_kwargs or {})}
    version = ModelVersion(kwargs.pop("model_version", DEFAULT_TABPFN_VERSION))
    return TabPFNRegressor.create_default_for_version(version, **kwargs)


def fit_with_pending(model, X, y, pending=None):
    """Fits the surrogate, hallucinating outcomes for configs already chosen this round.

    Kriging believer: each pending config is added to the training set with the model's own mean
    prediction as its outcome. The predicted spread, and with it the UCB, then shrinks around
    configs that are already running, so a synchronous round does not pick the same config twice.
    This plays the role of the second GP that LogPB2 fits on `current` with fake labels.
    """
    model.fit(X, y)
    if pending is None or len(pending) == 0:
        return model
    pending = pending.astype(X.dtype)
    y_pending = model.predict(pending).astype(y.dtype)
    model.fit(np.vstack((X, pending)), np.concatenate((y, y_pending)))
    return model


def predict_ucb(model, x_test, quantile=0.84, chunk_size=1000):
    """Predicts the `quantile` (0.84 = mean + 1 std, i.e. UCB with beta = 1) for each candidate, in chunks.

    One call over 10k candidates peaks at ~99 GB on CPU with TabPFN-3.5, while chunks of 1000 peak at
    ~12.5 GB (johannes/jobs/tabpfn_memory.sh). Candidates are scored independently given the training
    data; in that test the chunked scores differed by <1% and the argmax was the same.
    """
    return np.concatenate([
        model.predict(x_test[i:i + chunk_size], output_type="quantiles", quantiles=[quantile])[0]
        for i in range(0, len(x_test), chunk_size)
    ])


def check_tabpfn_surrogate(scheduler_name, tabpfn_kwargs=None):
    """Loads the configured checkpoint once and reports it.

    Called when a scheduler is constructed, so a missing token or download fails before any
    training instead of at the first exploit, and the job log states which model was used.
    """
    model = make_tabpfn_regressor(tabpfn_kwargs)
    rng = np.random.default_rng(0)
    model.fit(rng.uniform(size=(16, 3)), rng.uniform(size=16))
    model.predict(rng.uniform(size=(4, 3)))
    version = (tabpfn_kwargs or {}).get("model_version", DEFAULT_TABPFN_VERSION)
    print(f"[{scheduler_name}] TabPFN surrogate: model_version={version}, checkpoint={model.model_path}")
