"""
Base code from Ray Tune's Population Based Bandit (PB2) algorithm
(https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.pb2.PB2.html)
described in https://arxiv.org/pdf/2002.02518.pdf
"""
import logging
import ifbo
from copy import deepcopy
from typing import Dict, Optional, Tuple, List, Callable
import torch
import GPy.models
import numpy as np
import pandas as pd
from src.algorithms.TAF_utils import get_expected_improvement
from ray.tune import TuneError
from ray.tune.experiment import Trial
from ray.tune.schedulers import PopulationBasedTraining

from src.algorithms.algorithm_utils import process_data, get_indices_to_logtr, get_fixed_UCB, Fixed_TV_SquaredExp, \
    Unconstrained_Fixed_TV_SquaredExp, timing, encode_pending

from ifbo import PredictionResult


def import_pb2_dependencies():
    try:
        import GPy
    except ImportError:
        GPy = None
    try:
        import sklearn
    except ImportError:
        sklearn = None
    return GPy, sklearn


GPy, has_sklearn = import_pb2_dependencies()

if GPy and has_sklearn:
    from ray.tune.schedulers.pb2_utils import (
        normalize,
        optimize_acq,
        select_length,
        standardize, UCB, TV_SquaredExp,
)

logger = logging.getLogger(__name__)


@torch.no_grad()
def add_hallucinated_pending(model, X, y, pending):
    """Kriging believer for FT-PFN: adds the configs already chosen this round to the context, each with
    FT-PFN's own mean prediction as its value, so the UCB shrinks around them and the next pick moves
    elsewhere. `pending` rows must carry fresh curve ids (see `encode_pending`).

    FTPFN.forward shifts curve ids in place, so it only ever sees copies here. It also rejects targets
    outside [0, 1], and the mean of its bar distribution can stray past that through the tail buckets,
    so the hallucinated values are clamped.
    """
    logits = model(x_train=X.clone(), y_train=y.clone(), x_test=pending.clone())
    y_pending = model.model.criterion.mean(logits).squeeze(1).clamp(0., 1.)
    return torch.cat((X, pending)), torch.cat((y, y_pending))


@torch.no_grad()
def select_config(
        Xraw: np.array,
        yraw: np.array,
        current: list,
        newpoint: np.array,
        bounds: dict,
        log_scale_hyperparam: list,
        num_f: int = 2,
        acquisition_kwargs: dict = None,
):
    """Selects the next hyperparameter config to try.

    This function takes the formatted data, fits the GP model and optimizes the
    UCB acquisition function to select the next point.

    Args:
        Xraw: The un-normalized array of hyperparams, Time and
            Reward
        yraw: The un-normalized vector of reward changes.
        current: The hyperparams of trials currently running. This is
            important so we do not select the same config twice. If there is
            data here then we fit a second GP including it
            (with fake y labels). The GP variance doesn't depend on the y
            labels so it is ok.
        newpoint: The Reward and Time for the new point.
            We cannot change these as they are based on the *new weights*.
        bounds: Bounds for the hyperparameters. Used to normalize.
        num_f: The number of fixed params. Almost always 2 (reward+time)

    Return:
        xt: A vector of new hyperparameters.
    """
    X_raw, y_raw, newpoint = Xraw.astype(np.float32), yraw.astype(np.float32), newpoint.astype(np.float32)
    indices_to_logtr = get_indices_to_logtr(bounds, log_scale_hyperparam) + num_f
    Xraw = deepcopy(Xraw)
    Xraw[:, indices_to_logtr] = np.log(Xraw[:, indices_to_logtr])

    base_vals = np.array(list(bounds.values())).T
    base_vals[:, indices_to_logtr - num_f] = np.log(base_vals[:, indices_to_logtr - num_f])

    oldpoints = Xraw[:, :num_f]
    max_time = max(np.max(oldpoints[:, 1:num_f], axis=0), newpoint[1:2])
    min_time = min(np.min(oldpoints[:, 1:num_f], axis=0), newpoint[1:2])
    old_lims = np.concatenate((min_time, max_time)).reshape(oldpoints.shape[1], num_f-1)
    limits = np.concatenate((old_lims, base_vals), axis=1)

    X = np.concatenate((Xraw[:, :1], normalize(Xraw[:, 1:], limits)), axis=1)
    X[:, num_f:] = np.clip(X[:, num_f:], 0., 1.)

    y = (yraw - yraw.min()) / (yraw.max()-yraw.min()) * 0.8 # mhh, scale that up to 80 %?

    fixed = np.concatenate((newpoint[:1], normalize(newpoint[1:], old_lims)))
    # Configs already chosen this synchronous round. Each is a new run, so it gets a fresh curve id
    # rather than the id of the curve it cloned.
    pending = None if current is None else encode_pending(current, fixed, base_vals, indices_to_logtr - num_f,
                                                          first_new_curve_id=X[:, 0].max() + 1)
    model = ifbo.surrogate.FTPFN(version="0.0.1", device='cpu')

    n_evals = 10_000
    rand_hp = np.random.uniform(0, 1, (n_evals, X.shape[1] - num_f))
    x_test = np.concatenate((np.tile(fixed, (n_evals, 1)), rand_hp), axis=1) # .reshape(1, X.shape[1])
    X, y, x_test = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(x_test, dtype=torch.float32)

    if pending is not None:
        X, y = add_hallucinated_pending(model, X, y, torch.tensor(pending, dtype=torch.float32))

    out = model(x_train=X, y_train=y, x_test=x_test)
    prediction_results = PredictionResult(logits=out, criterion=model.model.criterion)
    ucb = prediction_results.ucb()
    # Get best acq value
    best_idx = torch.argmax(ucb).item()
    xt = x_test[best_idx, num_f:].numpy()

    # convert back...
    xt = xt * (np.max(base_vals, axis=0) - np.min(base_vals, axis=0)) + np.min(
        base_vals, axis=0
    )
    xt[indices_to_logtr - num_f] = np.exp(xt[indices_to_logtr - num_f])
    xt = xt.astype(np.float32)

    return xt


def lc_data_process(data, bounds):
    """Returns dataframe which is used as input for LC-PFN.

    This function processes the data from completed trials
    and returns them in a form that can be used as input for LC-PFN.
    """
    data = data.copy()
    df = data.sort_values(by="Time").reset_index(drop=True)
    df = df.astype({'Trial': 'str'})
    df['id_curves'] = df.groupby(["Trial"] + list(bounds.keys())).ngroup()
    df = df.dropna().reset_index(drop=True)
    df = df.sort_values(by="Time").reset_index(drop=True)
    return df


def explore(data, bounds, log_scale_hyperparam, current, base, old, config, hp_initializer=None):
    """Returns next hyperparameter configuration to use.

    This function primarily processes the data from completed trials
    and then requests the next config from the select_config function.
    It then adds the new trial to the dataframe, so that the reward change
    can be computed using the new weights.
    It returns the new point and the dataframe with the new entry.
    """
    df = lc_data_process(data, bounds)
    dfnewpoint = df[df["Trial"] == str(base)]

    if not dfnewpoint.empty:
        X, y = df[["id_curves", "Time", *list(bounds.keys())]].to_numpy(), df["Reward"].to_numpy()
        newpoint = df[df["Trial"] == str(base)].iloc[-1, :][["id_curves", "Time"]].values
        newpoint[1] += df["Time"].min()
        # set the new timestep
        new = select_config(X, y, current, newpoint, bounds, log_scale_hyperparam)

        new_config = config.copy()
        values = []
        for i, col in enumerate(bounds.keys()):
            if isinstance(config[col], int):
                new_config[col] = int(new[i])
                values.append(int(new[i]))
            else:
                new_config[col] = new[i]
                values.append(new[i])
    else:
        new_config = config.copy()
        if hp_initializer is not None:
            values = hp_initializer()
            for idx, col in enumerate(bounds.keys()):
                new_config[col] = values[idx]
        else:
            values = []
            for col in bounds.keys():
                if isinstance(config[col], int):
                    values.append(int(new_config[col]))
                else:
                    values.append(new_config[col])

    new_T = data[data["Trial"] == str(base)].iloc[-1, :]["Time"]
    new_Reward = data[data["Trial"] == str(base)].iloc[-1, :].Reward

    lst = [[old] + [new_T] + values + [new_Reward]]
    cols = ["Trial", "Time"] + list(bounds) + ["Reward"]
    new_entry = pd.DataFrame(lst, columns=cols)

    # Create an entry for the new config, with the reward from the
    # copied agent.
    data = pd.concat([data, new_entry]).reset_index(drop=True)

    return new_config, data


class LCPFNPB2(PopulationBasedTraining):
    """Implements the Population Based Bandit (PB2) algorithm.

    PB2 trains a group of models (or agents) in parallel. Periodically, poorly
    performing models clone the state of the top performers, and the hyper-
    parameters are re-selected using GP-bandit optimization. The GP model is
    trained to predict the improvement in the next training period.

    Like PBT, PB2 adapts hyperparameters during training time. This enables
    very fast hyperparameter discovery and also automatically discovers
    schedules.

    This Tune PB2 implementation is built on top of Tune's PBT implementation.
    It considers all trials added as part of the PB2 population. If the number
    of trials exceeds the cluster capacity, they will be time-multiplexed as to
    balance training progress across the population. To run multiple trials,
    use `tune.TuneConfig(num_samples=<int>)`.

    In {LOG_DIR}/{MY_EXPERIMENT_NAME}/, all mutations are logged in
    `pb2_global.txt` and individual policy perturbations are recorded
    in pb2_policy_{i}.txt. Tune logs: [target trial tag, clone trial tag,
    target trial iteration, clone trial iteration, old config, new config]
    on each perturbation step.

    Args:
        time_attr: The training result attr to use for comparing time.
            Note that you can pass in something non-temporal such as
            `training_iteration` as a measure of progress, the only requirement
            is that the attribute should increase monotonically.
        metric: The training result objective value attribute. Stopping
            procedures will use this attribute.
        mode: One of {min, max}. Determines whether objective is
            minimizing or maximizing the metric attribute.
        perturbation_interval: Models will be considered for
            perturbation at this interval of `time_attr`. Note that
            perturbation incurs checkpoint overhead, so you shouldn't set this
            to be too frequent.
        hyperparam_bounds: Hyperparameters to mutate. The format is
            as follows: for each key, enter a list of the form [min, max]
            representing the minimum and maximum possible hyperparam values.
        log_scale_hyperparam: List of hyperparameter names that should be
            transformed to be on logscale.
        quantile_fraction: Parameters are transferred from the top
            `quantile_fraction` fraction of trials to the bottom
            `quantile_fraction` fraction. Needs to be between 0 and 0.5.
            Setting it to 0 essentially implies doing no exploitation at all.
        log_config: Whether to log the ray config of each model to
            local_dir at each exploit. Allows config schedule to be
            reconstructed.
        require_attrs: Whether to require time_attr and metric to appear
            in result for every iteration. If True, error will be raised
            if these values are not present in trial result.
        synch: If False, will use asynchronous implementation of
            PBT. Trial perturbations occur every perturbation_interval for each
            trial independently. If True, will use synchronous implementation
            of PBT. Perturbations will occur only after all trials are
            synced at the same time_attr every perturbation_interval.
            Defaults to False. See Appendix A.1 here
            https://arxiv.org/pdf/1711.09846.pdf.
        custom_explore_fn: Optional function for custom exploration.
        kernel_kwargs: Optional arguments to pass to the GP kernel.
        acquisition_kwargs: Optional arguments to pass to the GP acquisition function.
        hp_initializer: Optional function to initialize hyperparameters.
    """

    def __init__(
            self,
            time_attr: str = "time_total_s",
            metric: Optional[str] = None,
            mode: Optional[str] = None,
            perturbation_interval: float = 60.0,
            hyperparam_bounds: Dict = None,
            log_scale_hyperparam: List = None,
            quantile_fraction: float = 0.25,
            log_config: bool = True,
            require_attrs: bool = True,
            synch: bool = False,
            custom_explore_fn: Optional[Callable[[dict], dict]] = None,
            kernel_kwargs: Dict = None,
            acquisition_kwargs: Dict = None,
            hp_initializer: Callable = None,
    ):

        gpy_available, sklearn_available = import_pb2_dependencies()
        if not gpy_available:
            raise RuntimeError("Please install GPy to use PB2.")

        if not sklearn_available:
            raise RuntimeError("Please install scikit-learn to use PB2.")

        hyperparam_bounds = hyperparam_bounds or {}
        for value in hyperparam_bounds.values():
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(
                    "`hyperparam_bounds` values must either be "
                    "a list or tuple of size 2, but got {} "
                    "instead".format(value)
                )

        if not hyperparam_bounds:
            raise TuneError(
                "`hyperparam_bounds` must be specified to use PB2 scheduler.")

        log_scale_hyperparam = log_scale_hyperparam or []
        for value in log_scale_hyperparam:
            if not isinstance(value, str):
                raise ValueError(f"'log_scale_hyperpam' value must be a string but got {type(value)}")

        super(LCPFNPB2, self).__init__(
            time_attr=time_attr,
            metric=metric,
            mode=mode,
            perturbation_interval=perturbation_interval,
            hyperparam_mutations=hyperparam_bounds,
            quantile_fraction=quantile_fraction,
            resample_probability=0,
            custom_explore_fn=custom_explore_fn,
            log_config=log_config,
            require_attrs=require_attrs,
            synch=synch,
        )

        self.last_exploration_time = 0  # when we last explored
        self.data = pd.DataFrame()

        self._hyperparam_bounds = hyperparam_bounds

        self._log_scale_hyperparam = log_scale_hyperparam
        if kernel_kwargs is None:
            kernel_kwargs = {}
        self.kernel_kwargs = kernel_kwargs

        if acquisition_kwargs is None:
            acquisition_kwargs = {}
        self.acquisition_kwargs = acquisition_kwargs

        self.hp_initializer = hp_initializer

        self.gp_statistics = {}
        # Current = trials running that have already re-started after reaching
        #           the checkpoint. When exploring we care if these trials
        #           are already in or scheduled to be in the next round.
        self.current = None

    def _save_trial_state(self, state, time, result, trial):

        score = super(LCPFNPB2, self)._save_trial_state(state, time, result, trial)

        # Data logging for PB2.

        # Collect hyperparams names and current values for this trial.
        names = []
        values = []
        for key in self._hyperparam_bounds:
            names.append(str(key))
            values.append(trial.config[key])

        # Store trial state and hyperparams in dataframe.
        # this needs to be made more general.
        lst = [[trial, result[self._time_attr]] + values + [score]]
        cols = ["Trial", "Time"] + names + ["Reward"]
        entry = pd.DataFrame(lst, columns=cols)

        self.data = pd.concat([self.data, entry]).reset_index(drop=True)
        self.data.Trial = self.data.Trial.astype("str")

    def _get_new_config(self, trial: Trial, trial_to_clone: Trial) -> Tuple[Dict, Dict]:
        """Gets new config for trial by exploring trial_to_clone's config using
        Bayesian Optimization (BO) to choose the hyperparameter values to explore.

        Overrides `PopulationBasedTraining._get_new_config`.

        Args:
            trial: The current trial that decided to exploit trial_to_clone.
            trial_to_clone: The top-performing trial with a hyperparameter config
                that the current trial will explore.

        Returns:
            new_config: New hyperparameter configuration (after BO).
            operations: Empty dict since PB2 doesn't explore in easily labeled ways
                like PBT does.
        """
        # If we are at a new timestep, we dont want to penalise for trials
        # still going.
        if self.data["Time"].max() > self.last_exploration_time:
            self.current = None

        new_config, data = explore(
            self.data,
            self._hyperparam_bounds,
            self._log_scale_hyperparam,
            self.current,
            trial_to_clone,
            trial,
            trial_to_clone.config,
            self.hp_initializer
        )
        # Important to replace the old values, since we are copying across
        self.data = data.copy()

        # If the current guy being selecting is at a point that is already
        # done, then append the data to the "current" which contains the
        # points in the current batch.
        new = [new_config[key] for key in self._hyperparam_bounds]

        new = np.array(new)
        new = new.reshape(1, new.size)
        if self.data["Time"].max() > self.last_exploration_time:
            self.last_exploration_time = self.data["Time"].max()
            self.current = new.copy()
        else:
            self.current = np.concatenate((self.current, new), axis=0)
            logger.debug(self.current)

        if self._custom_explore_fn:
            new_config = self._custom_explore_fn(new_config)
            assert (
                    new_config is not None
            ), "Custom explore function failed to return a new config"

        return new_config, {}
