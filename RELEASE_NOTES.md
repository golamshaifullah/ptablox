# PTABlox 0.13.0 exact delayed-acceptance release notes

## What this package does

PTABlox 0.13.0 adds exact two-stage delayed acceptance for nonlinear TEMPO2 timing parameters.
A fixed block-quadratic approximation is used only in stage one. A proposal cannot enter the
chain without the exact Enterprise/TEMPO2 stage-two correction. The target distribution is
therefore the exact Enterprise/TEMPO2 posterior, subject to the normal assumptions of the
symmetric Metropolis proposals used by this implementation.

The package supports automatic selection of all fitted scalar TEMPO2 parameters that libstempo
exposes with finite, non-zero par-file errors. Parameters are grouped into spin, astrometry,
dispersion, binary, glitch, jump, and other blocks. One timing block is selected per iteration.

## Main changes

- `params: "all_fit"` automatic timing-parameter selection.
- Physical timing blocks with configurable maximum block size.
- Random-scan schedule: one timing block per sampler iteration.
- Fixed block-quadratic stage-one surrogate.
- Mandatory exact Enterprise/TEMPO2 stage-two correction.
- Persistent live TEMPO2 state with rollback after exceptions.
- Periodic live-state drift verification.
- Separate cache entries for separate approximate targets.
- Config migration and timing-vector inspection commands.

## Commands

```bash
python -m pip install --force-reinstall ./ptablox-0.13.0-py3-none-any.whl

ptablox-exact-da-upgrade-config OLD_CONFIG.json \
  --out ALL_TIMING_EXACT_DA.json \
  --outdir /path/to/new/run

ptablox-exact-da-inspect ALL_TIMING_EXACT_DA.json \
  --out timing_selection.json

ptablox-run ALL_TIMING_EXACT_DA.json
```

## Verification performed

### Unit and installed-wheel tests

Nine tests pass from both the source tree and a fresh wheel installation. They cover:

- all-fit timing selection and zero-error rejection;
- physics-block construction;
- frozen quadratic evaluation;
- exact delayed-acceptance sampling against a deliberately biased approximate target;
- exact-call reduction in the toy target;
- cache isolation between different approximate targets;
- rollback of mutated TEMPO2 state after an exact-likelihood exception;
- config migration;
- one timing block per random-scan iteration.

### Real J0030+0451 integration

The installed wheel was run with the supplied J0030 EPTA DR2 files and the real
Enterprise/libstempo/TEMPO2 likelihood path.

- TOAs: 3,347
- total sampled dimensions: 44
- nonlinear timing dimensions: 26
- white-noise dimensions: 16
- red-noise dimensions: 2
- exact likelihood repeat difference: 0
- non-finite states: none
- TEMPO2 exception restores: 0
- TEMPO2 drift restores: 0

Selected J0030 timing parameters:

```text
ELONG ELAT F0 F1 DM DM1 DM2 PMELONG PMELAT PX
JUMP1 JUMP2 JUMP3 JUMP4 JUMP5 JUMP6 JUMP7 JUMP8 JUMP9
JUMP11 JUMP12 JUMP13 JUMP14 JUMP15 JUMP16 JUMP17
```

## Performance status

A 50-iteration installed-wheel comparison used the same J0030 model and random-scan timing
schedule.

| measurement | exact DA | exact timing baseline |
|---|---:|---:|
| process wall time, including construction/calibration | 11.98 s | 10.03 s |
| sampler-loop time reported by PTABlox | 1.63 s | 2.16 s |
| timing stage-one rejections | 11/50 | n/a |
| surrogate calibration exact calls | 69 | 0 |
| total exact likelihood calls | 211 | 152 |

The sampler loop was faster after setup, but the 69-call surrogate calibration made the full
short run slower. This release is therefore a correct architecture and integration baseline,
not a demonstrated end-to-end speedup.

The next performance work is to reduce calibration cost, improve stage-one filtering by block,
and benchmark long chains where fixed setup cost can amortize. A production speed claim also
requires long-chain posterior and transition-kernel validation in the native deployment
environment.

## Scope and limitations

- Exact delayed acceptance currently requires symmetric proposals.
- Automatic selection covers scalar timing parameters exposed by the installed libstempo.
- Parameters with zero or non-finite par-file errors are rejected because the Enterprise timing
  block uses sigma-scaled coordinates.
- J0030 validates spin, astrometry, dispersion-polynomial, and jump blocks. Binary and glitch
  grouping is implemented and unit-tested, but has not been exercised on a real binary/glitch
  pulsar in this release.
- The approximate model is fixed. It is not adapted during production sampling.
