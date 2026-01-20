# Synthetic J0030+0451 tutorial example

This example is a deterministic synthetic dataset generated from the uploaded
`02_Enterprise_SinglePSR.ipynb` procedure with a fixed NumPy seed.  It is meant
for package tests and sampler development, not as a replacement for the original
unseeded Colab realization.

Reference check in the sandbox:

```bash
source tools/sandbox_env.sh
ptablox-check-synthetic-j0030
ptablox-run-tutorial-mcmc-j0030 --niter 100
```

Expected reference values for the packaged synthetic realization:

```text
lnprior = -9.63993858658688
loglike = 16165.619086214552
```
