# J0030+0451 RN example

This example assumes the uploaded sandbox files are present under `/mnt/data`.

```bash
export TEMPO2=/mnt/data/tempo2_runtime/opt/tempo2/share/tempo2
export PATH=/mnt/data/tempo2_runtime/opt/tempo2/bin:$PATH
export LD_LIBRARY_PATH=/mnt/data/runtime_extra_libs:/mnt/data/tempo2_runtime/opt/tempo2/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/mnt/data/ptablox_dev/src:/mnt/data/ptablox_dev/tools/sandbox_stubs:/mnt/data/build_libstempo313:/mnt/data/conda_extract/enterprise/site-packages:/mnt/data/conda_extract/enterprise_extensions/site-packages:$PYTHONPATH

python /mnt/data/ptablox_dev/scripts/smoke_j0030.py --niter 25
python /mnt/data/ptablox_dev/scripts/check_enterprise_j0030.py
```
