# Running on RWTH infrastructure

## What is confirmed

The initial RWTHjupyter session reported Python 3.9.7, PyTorch 2.4.1+cpu,
TorchVision 0.19.1+cpu and `torch.cuda.is_available() == False`. Its NMS native
operator check passed after reinstalling matching CPU builds. That proves
the repaired CPU environment, not GPU access.

This project uses **Python 3.11 or 3.12**. Select the corresponding generic
profile from RWTHjupyter before installing it; keep the GPU model server and
the optional detector training environment separate.

## CPU preparation

Upload the source archive, extract it into your own working directory, and
open a terminal in the extracted repository. Do not put the project in course
materials directories. The project includes `notebooks/00_get_started.ipynb`
for the same basic environment and integration checks.

```bash
python --version
python -m pip install --user -e .
python -m dde doctor
python -m unittest discover -s tests -v
python -m dde demo --output runs/synthetic-demo
```

On an environment that supports virtual environments, prefer a dedicated venv
instead of `--user`. The notebook uses the currently selected kernel's interpreter.
The demo has no model inference and no pretrained weights download.

## Establish GPU access before large downloads

RWTH's [Jupyter FAQ](https://jupyter.pages.rwth-aachen.de/documentation/FAQ.html)
says GPUs are available to selected courses and asks other users to contact
support. A generic CPU profile is not proof of GPU eligibility. Ask RWTH support
which GPU route and storage allocation your account may use for this project.

There is a separate [HPC JupyterHub service](https://help.itc.rwth-aachen.de/service/rhr4fjjutttf/article/689934fec5a34c909c54606f6bc2e827/).
RWTH's [CLAIX first steps](https://help.itc.rwth-aachen.de/en/service/rhr4fjjutttf/article/d3d2f15d0313496eac7ff1e6190b64c8/)
describe an HPC account, separate MFA and network access. Access to ordinary
RWTHjupyter does not establish access to a GPU allocation on CLAIX.

The ordinary Jupyter FAQ lists 4 GiB persistent home storage. The BDD publisher
lists the 100K image package alone at roughly 5.3 GB compressed, before model
weights and extraction. Use an approved project/scratch location or a small
authorized subset; do not begin with a full download into that home quota.
[BDD download sizes](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

When you receive a GPU allocation, check it from the allocated compute session:

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
```

If CUDA is available:

```bash
python -c 'import torch; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory / 2**30)'
```

Record GPU model, memory, driver, runtime, storage path and allocation limits.
Those facts determine the model settings and batch size. Do not infer them from
profile names. Run GPU workloads on the allocated compute resources, not the
HPC login node.

Docker is an option for a GPU workstation. On managed HPC, follow the site's
supported container/environment process instead; the provided Docker command
is not an assertion that the university permits Docker on compute nodes.
