# TabPFN surrogates for PB2

This branch adds two PB2 variants that use TabPFN-3.5 as the surrogate and makes them run end to end. It also stops the population from picking near-duplicate configs within one synchronous round, in both TabPFN variants and in the FT-PFN variant (LCBO). This document covers:

- [the variants](#the-variants);
- [the environment they need](#environment);
- [what was fixed](#fixes-to-the-tabpfn-variants);
- [the duplicate fix](#same-round-duplicates-hallucinated-pending-configs);
- [how it was checked](#verification);
- [what is still open](#known-issues-not-addressed-here).

The TabPFN variants were written by Ali. This branch first imports his files unchanged, then fixes them in a separate commit, so `git diff` against that commit shows every change.

## The variants

| `type` in the config | Class / file | Surrogate | Training data |
|---|---|---|---|
| `logtabpfnpb2` | `LOGTABPFNPB2` / `src/algorithms/log_tabpfn_pb2.py` | TabPFN | as in `log_pb2` (PB2*): X = `[Time, R_before, HPs]`, y = standardised reward change per step; the data window is still chosen by `select_length` |
| `lctabpfnpb2` | `LCTABPFNPB2` / `src/algorithms/lc_tabpfn_pb2.py` | TabPFN | as in `LCPFNPB2`: learning-curve rows X = `[curve id, time, HPs]`, y = reward min-max scaled to [0, 0.8] |
| `LCPFNPB2` (LCBO) | `LCPFNPB2` / `src/algorithms/lc_pb2.py` | FT-PFN (ifBO) | unchanged; only the [pending-config handling](#same-round-duplicates-hallucinated-pending-configs) is new |

Both TabPFN variants score 10,000 uniformly random hyperparameter candidates, all with the new point's fixed features. They pick the one with the highest 0.84 quantile, which is mean + 1 std under a Gaussian, i.e. UCB with beta = 1.

The configs are `configurations/lc-pfn/online_wide/{log_tabpfn_pb2,lc_tabpfn_pb2}.py`. The `example_*` configs next to them are the same configs shrunk for smoke tests.

### The model is named explicitly

The model is selected with `tabpfn_kwargs` in the scheduler config:

```python
"tabpfn_kwargs": {"model_version": "v3.5"},
```

`src/algorithms/tabpfn_utils.py` builds the model with `TabPFNRegressor.create_default_for_version`. If a config sets no version, the default is `DEFAULT_TABPFN_VERSION = "v3.5"`, never whatever the installed tabpfn package defaults to. Upgrading tabpfn therefore cannot silently swap the surrogate.

When a scheduler is constructed, it loads the checkpoint once and prints it:

```
[LOGTABPFNPB2] TabPFN surrogate: model_version=v3.5, checkpoint=.../tabpfn-v3.5-20260909.safetensors
```

A missing token or failed download therefore stops the run before any training. Other keys in `tabpfn_kwargs` (for example `n_estimators`) are passed on to the TabPFN constructor.

Package and model versions are numbered separately. tabpfn **9.1.0**, the newest release, ships the **TabPFN-3.5** model; tabpfn 2.1.0 is the v2 model.

## Environment

TabPFN-3.5 needs tabpfn ≥ 9, which in turn needs Python ≥ 3.10, torch ≥ 2.5 and pydantic ≥ 2.8. The original environment (`requirements.txt`: Python 3.9, torch 2.1.2, pydantic 1.10) cannot satisfy that. `requirements/tabpfn/` defines a Python 3.11 environment for it:

| File | Purpose |
|---|---|
| `requirements.in` | the packages; every deviation from `requirements.txt` is commented |
| `constraints.txt` | keeps the jax/brax stack at the versions that worked before. `src/rl/env_classes.py` imports the brax envs eagerly, and brax 0.9.3 predates current jax |
| `overrides.txt` | scipy 1.13.1: GPy 1.13.1 declares scipy < 1.12, ifBO needs ≥ 1.13.1, and the old environments already ran GPy on 1.13.1 |
| `ray_pydantic2_fix.pth` | lets Ray 2.8.1 start under current pydantic 2 (see below) |
| `requirements.lock.txt` | the exact versions the build resolved to |

The version choices that need explaining:

| Package | Version | Why |
|---|---|---|
| Python | 3.11 | TabPFN needs ≥ 3.10; Ray 2.8.1 ships wheels up to 3.11 |
| tabpfn | 9.1.0 | ships TabPFN-3.5 |
| torch | 2.5.1 (CPU wheels) | TabPFN needs ≥ 2.5. 2.5 is the last release before `torch.load` defaults to `weights_only=True`, which old RLlib checkpoint code may trip on |
| ray | 2.8.1 as `ray[tune,rllib]` | unchanged version, but without the `[default]` extra, which pins pydantic < 2 and which MetaPB2 does not need |
| scikit-learn | ≥ 1.4.2 (was 1.3.2) | TabPFN pulls in skrub, which needs it |
| setuptools | < 81 | Ray 2.8.1 imports `pkg_resources` at startup; uv venvs ship without setuptools, and newer setuptools drops `pkg_resources` |

**Ray 2.8.1 under pydantic 2.** Ray's `ray/_private/pydantic_compat.py` patches `pydantic._internal._model_construction` right after a bare `import pydantic`. Newer pydantic 2 releases load that submodule lazily, so Ray's dashboard and agent crash at startup with `module 'pydantic._internal' has no attribute '_model_construction'`, and the Ray node goes down with them. `ray_pydantic2_fix.pth` preloads the submodules Ray patches in every Python process of the venv.

**Building it** (on a machine where running Python is allowed):

```bash
uv python install 3.11
uv venv --python 3.11 .venv-tabpfn
uv pip install --python .venv-tabpfn/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-tabpfn/bin/python \
    -r requirements/tabpfn/requirements.in \
    -c requirements/tabpfn/constraints.txt \
    --override requirements/tabpfn/overrides.txt \
    "ifbo @ git+https://github.com/JohannesHog/ifBO.git@58107ba4b7bbe4ae1aeefd472be050589dbeb5c8"
cp requirements/tabpfn/ray_pydantic2_fix.pth .venv-tabpfn/lib/python3.11/site-packages/
```

The CPU torch is installed first; `2.5.1+cpu` satisfies the `torch==2.5.1` pin, so the second step keeps it. The ifBO line is the Python 3.9-compatible fork that FT-PFN comes from. The lock file was produced with an editable local checkout of that same commit.

**Model weights and licence.** TabPFN-2.5 and newer weights, including TabPFN-3.5, are under a non-commercial licence and are gated:

1. Accept the TabPFN-3.5 licence at <https://ux.priorlabs.ai> (Licenses page).
2. Provide your PriorLabs API key, either as `TABPFN_TOKEN` or in `~/.cache/tabpfn/auth_token`. tabpfn reads both itself.

Keep the key out of shared directories. Batch jobs should set `TABPFN_NO_BROWSER=1` so tabpfn never tries to open a browser for the login. TabPFN-2 weights (`model_version: "v2"`) download without a key.

**Comparability.** Python, torch, scikit-learn and pydantic all changed relative to the original environment. Results from this environment are not directly comparable with runs from the old one, so rerun the baselines here before comparing surrogates.

## Fixes to the TabPFN variants

Before these fixes, neither variant could complete a real run.

| # | Problem | Symptom | Fix |
|---|---|---|---|
| 1 | `LOGTABPFNPB2` was never imported in `config_processor.py` | every `logtabpfnpb2` config raised `NameError` before training | each TabPFN scheduler is imported inside its own dispatch branch |
| 2 | `lc_tabpfn_pb2` (and with it `tabpfn`) was imported at the top of `config_processor.py` | in an environment without tabpfn, **every** config failed at import, not just the TabPFN ones | same lazy import as #1 |
| 3 | after the class was renamed, `log_tabpfn_pb2.py` still called `super(LogPB2, self)` | `NameError` when the scheduler was built | uses `LOGTABPFNPB2` |
| 4 | the candidates were concatenated without `axis=1` | `ValueError` at the first pick (with 3 HPs) | `axis=1` |
| 5 | `newpoint` comes from a row of a mixed-dtype frame, so it was an object array, and the candidates and the pick inherited that | `np.exp` on the log-scaled `lr` raised `TypeError` at the first pick | cast `newpoint` to float |
| 6 | LC variant: the min-max scaling divides by zero when all rewards are equal, which is normal early on in `mountain_car`, where every trial sits at -200 | NaN targets made `TabPFNRegressor.fit` raise | a constant target. TabPFN handles that natively: the UCB is flat and the argmax picks a random candidate |
| 7 | TabPFN was given torch tensors and a 2-D y | fragile input handling | NumPy arrays and a 1-D y |
| 8 | predicting all 10k candidates in one call needs ~99 GB with TabPFN-3.5 on CPU | runs were OOM-killed at the first real pick | `tabpfn_utils.predict_ucb` predicts in chunks of 1000 |

Memory and time of one TabPFN-3.5 surrogate call on 8 CPUs (fit plus 10k-candidate prediction), from `scripts/surrogate_checks/tabpfn_memory.py`:

| Training rows | One call: peak RSS | One call: time | Chunks of 1000: peak RSS | Chunks of 1000: time |
|---|---|---|---|---|
| 200 | 99.4 GB | 57 s | 12.3 GB | 38 s |
| 1000 | 99.2 GB | 79 s | 12.5 GB | 71 s |

Chunked scores differed from unchunked ones by < 1%, and the argmax was the same. A full run (8 PPO trials, Ray and the loaded model) already takes ~25 GB before TabPFN, so request about 64 GB per run. A real run makes roughly 40 surrogate calls.

## Same-round duplicates: hallucinated pending configs

**The problem.** PB2 here runs synchronously with 8 trials and `quantile_fraction` 0.25, so two trials exploit per round, one after the other. The second one is scored on the same data as the first, so it tends to land in the same UCB peak. That's especially likely when both clone the same top trial. The configs already chosen in the round are tracked in the scheduler's `current`, but they were handled unevenly:

- `log_pb2` (PB2*) fits a second GP that includes them with fake labels, which shrinks the variance around them.
- `LCPFNPB2` (LCBO) accepted `current` but never used it.
- The TabPFN copies had the GP code commented out.

**The fix: Kriging believer.** Before scoring the candidates, each pending config is added to the training data, with the surrogate's own mean prediction as its outcome. The model then treats the pending config as already known, so the uncertainty, and with it the UCB, shrinks around it and the next pick moves elsewhere. The parts:

- `algorithm_utils.encode_pending` encodes pending configs exactly like candidates. It works on a copy of `current`.
- `tabpfn_utils.fit_with_pending` does the hallucinated refit for TabPFN.
- `lc_pb2.add_hallucinated_pending` does it for FT-PFN.

A pending config adds one cheap fit and one prediction for a single row; the 10k-candidate prediction still runs only once.

**Learning-curve format: a fresh curve id.** A pending config is a new run, not a further point on the curve it cloned (`explore()` already starts a new curve for it). So it gets a fresh curve id (`encode_pending(..., first_new_curve_id=...)`). Hallucinating it under the cloned curve's id would tell the model "the cloned curve's next value is already known". That reshapes the whole UCB surface instead of just the area around the pending config, as the table below shows.

**FT-PFN details:**
- `FTPFN.forward` shifts curve ids in place, so it only ever gets copies.
- It rejects targets outside [0, 1], and the mean of its bar distribution can stray past [0, 1] through the tail buckets, so hallucinated values are clamped.

**Measured effect** (`scripts/surrogate_checks/{log,lc}_pending_test.py`). Synthetic data peaks at HPs = 0.3; 10k candidates are scored before and after hallucinating the first pick. Distances are in normalised HP space.

| Variant | UCB at the pending config | Its neighbourhood (< 0.1) | Rest of the space | Next pick moved |
|---|---|---|---|---|
| log-TabPFN | 1.679 → 1.654 (−1.5%) | 1.631 → 1.626 | 0.144 → 0.149 | 0.07 |
| LC-TabPFN, fresh curve id | 0.616 → 0.496 (−19%) | 0.587 → 0.517 | 0.415 → 0.399 | 0.19 |
| LC-TabPFN, cloned curve's id (not used) | 0.616 → 0.505 | 0.587 → 0.526 | **0.415 → 0.463** | 0.19 |
| LCBO (FT-PFN), fresh curve id | 0.625 → 0.505 (−19%) | 0.615 → 0.506 | 0.185 → 0.180 | 0.44 |

How to read it:
- In both LC variants the effect is local and clearly moves the next pick.
- Under the cloned curve's id, LC-TabPFN's UCB rises by 12% across the rest of the space, and its spread across candidates halves (0.079 → 0.041).
- In the log format, one hallucinated point among 200 barely changes TabPFN-3.5's predictive spread. The next pick differs but stays in the same peak.

**Note:** LCBO's behaviour changes on this branch, so its results here are not comparable with earlier LCBO runs.

## Verification

- `scripts/surrogate_checks/`: the memory measurement and both hallucination checks above.
- **Smoke runs:** the `example_*` configs are the real configs shrunk to 20k timesteps (batch 1k, perturbation every 5k). They keep the same environments, search space, log-scaled `lr`, model and population of 8. The population matters: with fewer trials only one trial exploits per round and the pending-config code never runs. All three schedulers passed on `mountain_car` (all rewards equal early) and on `acrobot`.
- **Real runs:** `moab_id` 0 of `log_tabpfn_pb2` and `lc_tabpfn_pb2` loaded TabPFN-3.5 and got past their first TabPFN picks. They were still running when this was written.

Run a smoke test and a real run from the repo root:

```bash
python -m src.run_experiment --moab_id 0 --config_file_name example_log_tabpfn --experiment_dir configurations/lc-pfn/online_wide
python -m src.run_experiment --moab_id 0 --config_file_name log_tabpfn_pb2     --experiment_dir configurations/lc-pfn/online_wide
```

## Known issues, not addressed here

- **LCBO with all-equal rewards.** The min-max scaling gives FT-PFN NaN targets. Its UCB is then all NaN, and `torch.argmax` returns index 0, i.e. the first random candidate (confirmed by `lc_pending_test.py`). The LC-TabPFN variant guards this case (fix #6). LCBO, the baseline, was left as is.
- **Curve id as a feature.** In LC-TabPFN, the curve id is a plain numeric feature, so TabPFN may read meaning into an arbitrary `ngroup()` index.
- **Initialiser mismatch.** `log_tabpfn_pb2.py` has `use_hp_initializer` off, while `pb2_star.py` (PB2*) has it on. A comparison between the two therefore changes the initialiser as well as the surrogate.
- **Window search still fits GPs.** With more than 200 rows, the log variant still fits a series of GPy GPs in `select_length` just to choose the data window.
- **Ignored arguments.** The TabPFN variants accept `kernel_kwargs` and `acquisition_kwargs` but ignore them; the acquisition is always the 0.84 quantile.
- **Results don't record the model version.** The `algorithm` field in the results is the scheduler type, so runs with different TabPFN versions share one label.
- **`log_pb2` modifies `current` in place.** It log-transforms the scheduler's `self.current` in place, so a third exploit in the same round would log-transform it twice. With 8 trials and `quantile_fraction` 0.25 there are only two exploits per round, so current configs are not affected.
- **Speed.** A new `TabPFNRegressor` is built for every pick, and each pick takes ~40–70 s on 8 CPUs.
