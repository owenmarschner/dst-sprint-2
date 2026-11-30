# Data Science Toolbox — Sprint 2: Layers of FUN :)

Compare neural networks for land-use and land-cover classification on EuroSAT satellite images, and assess how their computational requirements scale to 1,000 times as much data. See the [assessment brief](brief/sprint-2-description.pdf) and [updated rubric](brief/sprint-2-updated-rubric.pdf).

## Deadline

The group report and individual reflections are due on Blackboard by **12 noon on Wednesday 2 December 2026 (Week 11)**.

## Reading order

1. Read the [group report](Report/Report.pdf) for the methods, results and conclusions.
2. Read the [data documentation](data/README.md) for the shared split of 21,600 training images and 5,400 held-out test images.
3. Use the individual workflows below to inspect model development. The [shared-laptop training notebooks](Report/Shared_laptop_run) contain the final runs used for the group comparison.
4. Open the [benchmark notebook](Report/benchmark.ipynb) for the comparison of test accuracy, inference throughput, GPU memory and scaling. The notebook includes the recorded outputs.

## Group members and notebooks

| Group member | Individual work | Shared-laptop training run |
| --- | --- | --- |
| Alice | [Two-layer CNN workflow](individual-workflows/Alice) | [Two-layer CNN](Report/Shared_laptop_run/alice_final_model_gpu.ipynb) |
| Tyler | [ResNet-18 from scratch workflow](Report/Shared_laptop_run/Tyler_final_model.ipynb), including validation and scaling experiments | [ResNet-18 from scratch](Report/Shared_laptop_run/Tyler_final_model.ipynb) |
| Oliwer | [ImageNet-pretrained ResNet-18 workflow](individual-workflows/Oliwer/ResNet18_ImageNet.ipynb) | [ImageNet fine-tuning](Report/Shared_laptop_run/Oli-Finalmodel.ipynb) |
| Emily | [SSL4EO-S12 workflow](individual-workflows/Emily) | [Sentinel-2 fine-tuning](Report/Shared_laptop_run/emily_final_model.ipynb) |
| Owen | [Frozen SatMAE workflow](individual-workflows/Owen/SatMAE.ipynb) and [published-split comparison](individual-workflows/Owen/SatMAE-SMARTIES-Split.ipynb) | [SatMAE feature extraction and head fitting](Report/Shared_laptop_run/Owen-FinalModel.ipynb) |

## Reproducing the shared benchmark

1. Clone this repository. The EuroSAT JPEGs are included under `data/train/` and `data/test/`.
2. Set up a Python environment with Jupyter and CUDA-enabled `torch` and `torchvision` on a machine with an NVIDIA GPU. Install `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow` and `psutil`. Emily’s run also uses `torchgeo`, `timm` and `seaborn`, and Owen’s uses `rshf`. You can use separate environments if needed. The pretrained weights may download on first use.
3. Run the five training notebooks above with `Report/Shared_laptop_run/` as their working directory so that notebook-relative paths resolve. If Emily’s setup cell fails on `import packages`, remove that line. The notebook imports its dependencies explicitly below it. Record the path to each checkpoint produced by the training notebooks.
4. In [the benchmark notebook](Report/benchmark.ipynb), set `ENV_PYTHONS` to the Python executables for your environments and `CHECKPOINT_OVERRIDES` to the saved checkpoint paths. Make sure `REPO_ROOT` resolves to your clone. Set `SMOKE_TEST = True` for a quick check, then switch it to `False` for the full benchmark. The shared run used an NVIDIA GeForce RTX 3070 Laptop GPU.
