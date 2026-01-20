# PTABlox v0.5.0 run report

## Release status

PTABlox v0.5.0 is a single-pulsar science beta. It is not a production 1.0 release.

This release includes the v0.3/v0.4 items requested before considering production use:

- config-driven execution (`ptablox run config.json`)
- default J0030 config generator
- checkpoint/restart workflow
- chain output as `chain.npz` and `chain.csv`
- run directory with `README_RUN.txt`, `diagnostics.json`, `posterior_summary.json`
- acceptance diagnostics by move
- delayed-acceptance stage counts
- likelihood/prior call accounting
- posterior summaries with quantiles and rough ESS
- proposal-scale tuning suggestions
- warmup scale/covariance adaptation
- baseline comparison hook
- enterprise-backed full component suite with nonlinear timing DA move

## Primary CLI

```bash
ptablox run --write-default --default-path j0030.json
ptablox run j0030.json
ptablox resume j0030.json run_dir/checkpoints/checkpoint_latest.npz
ptablox summarize run_dir
ptablox compare run_dir baseline_posterior_summary.json
```

Legacy J0030 smoke-test commands remain available.

## Sandbox validation performed

Pure/package tests:

```text
pytest -q tests/test_config_run_management.py tests/test_priors_sampler.py tests/test_parameters_vector.py
8 passed
```

Integration smoke run:

```text
model: full_timing_components
pulsar: J0030+0451
nobs: 3347
timing parameters: F0, F1
components: nonlinear_timing, white, RN, DM GP, scattering GP, solar wind, expdip
niter after resume: 16
n_dim: 28
finite_logpost: true
sync_ok: true
final_repeat_absdiff: 0.0
self baseline compare: true, 28 parameters compared
```

The test run produced:

```text
/mnt/data/ptablox_runs/v050_j0030_smoke/config.resolved.json
/mnt/data/ptablox_runs/v050_j0030_smoke/chain.npz
/mnt/data/ptablox_runs/v050_j0030_smoke/chain.csv
/mnt/data/ptablox_runs/v050_j0030_smoke/diagnostics.json
/mnt/data/ptablox_runs/v050_j0030_smoke/posterior_summary.json
/mnt/data/ptablox_runs/v050_j0030_smoke/checkpoints/checkpoint_latest.npz
```

## Known limitations blocking 1.0

- This is still enterprise-backed, not a standalone likelihood engine.
- Long-chain posterior correctness is not yet demonstrated.
- Baseline comparison to a trusted PTMCMC/enterprise run still needs to be performed by running a proper baseline.
- ECORR remains optional/off for this EPTA J0030 data bundle because the reference ECORR helper expects NANOGrav-style channelized backend masks.
- Only F0/F1 nonlinear timing was used in the integration run. More timing parameters should be added gradually.
- The rebuilt libstempo runtime in this sandbox can be fragile if many pulsars are constructed repeatedly in one process.
- No full PTA/multipulsar model is implemented.

## Recommendation

Use v0.5.0 only for controlled single-pulsar beta testing. Do not use it as a production science result generator without longer chains and baseline comparison.
