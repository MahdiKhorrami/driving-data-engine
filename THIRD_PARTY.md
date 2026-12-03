# Models, datasets and dependencies

No dataset images, downloaded model weights or third-party source trees are
vendored in this repository. The Python integration and validation code was
developed for this project with coding-assistant support. The author should be
able to explain and reproduce its decisions and experiments.

| Resource | Role | Attribution / terms |
| --- | --- | --- |
| BDD100K | Automotive images and reference labels | [Official toolkit](https://github.com/bdd100k/bdd100k); Yu et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, CVPR 2020. Dataset terms are separate from toolkit code. |
| Qwen2.5-VL-7B-Instruct | Proposed VLM annotation backend | [Model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), Apache 2.0 weights; Bai et al., *Qwen2.5-VL Technical Report*. |
| PyTorch / TorchVision | Detector architecture, weights and training framework | [PyTorch](https://github.com/pytorch/pytorch), [TorchVision](https://github.com/pytorch/vision); preserve their respective notices when redistributing them. |
| CVAT | Human annotation review | [CVAT](https://github.com/cvat-ai/cvat); used through its annotation format, no source vendored. |
| vLLM | Proposed GPU serving engine | [vLLM](https://github.com/vllm-project/vllm), Apache 2.0. |
| Pillow / FastAPI / Uvicorn | Images and optional API | Dependencies carry their own licenses. |

Starting from existing models and tools is part of the engineering design.
The repository's contribution is the data contract, orchestration, evaluation,
review provenance, failure handling and reproducible experiments around them.
