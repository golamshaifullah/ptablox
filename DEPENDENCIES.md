# PTABlox dependency policy

PTABlox >=0.5.1 declares normal Python dependencies in wheel metadata:

- numpy
- scipy
- astropy
- enterprise-pulsar
- enterprise-extensions

`libstempo` is intentionally not a hard dependency because it is compiled against Tempo2 and is usually installed through conda or inherited from a Tempo2/libstempo container. If Tempo2 is already installed and pip builds are acceptable in your environment, install the optional extra:

```bash
pip install 'ptablox[tempo2]'
```

For HPC/Apptainer use, prefer inheriting Tempo2/libstempo from a base image and installing PTABlox with normal dependencies:

```bash
pip install ptablox-0.5.1-py3-none-any.whl
ptablox doctor
```

If your base image already contains all Python dependencies and you want a frozen environment, use:

```bash
pip install --no-deps ptablox-0.5.1-py3-none-any.whl
ptablox doctor
```
