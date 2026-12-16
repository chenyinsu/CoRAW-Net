# CoRAW-Net: Collaborative Color–Texture Modeling for Low-Light RAW Image Enhancement

CoRAW-Net is a collaborative representation learning framework for low-light RAW image enhancement. It explicitly models texture and chromatic information as complementary attributes: texture-oriented features are enhanced to recover structural details, while color-oriented features preserve chromatic fidelity. The two representations are then collaboratively fused for reconstruction.

> **Paper:** *CoRAW-Net: Collaborative Color–Texture Modeling for Low-Light RAW Image Enhancement*  
> **Status:** Accepted. Full publication metadata and the final BibTeX entry will be added when available.

## Overview

Low-light RAW enhancement is challenging because severe noise and insufficient illumination can simultaneously degrade fine structures and color information. Treating texture recovery only as a by-product of denoising may limit the ability to preserve both attributes.

CoRAW-Net follows an attribute-oriented design:

1. **Texture enhancement.** The Texture Enhancement Network (TEN) extracts gradient cues with fixed Sobel operators and combines them with learned feature representations. A QKV-based attention operation and learnable feature balancing are used to enhance texture-related responses.
2. **Chromatic representation.** The color-oriented branch builds on the chromatic modeling components of the DNF framework. These inherited components are used as the color representation pathway rather than claimed as a new contribution of CoRAW-Net.
3. **Collaborative fusion.** Texture and color features are integrated before final reconstruction. In the current code snapshot, the fusion implementation is provided by the `FFM` module in `models/dnf_utils/gaf.py`, which uses channel attention, convolutional feature interaction, spatial attention, and residual aggregation.

The central design principle is to **decouple attributes for specialized representation learning and re-couple them for collaborative reconstruction**.

## Method Components

### Texture Enhancement Network (TEN)

The implementation in `models/dnf_utils/ten.py`:

- computes horizontal and vertical gradient responses using fixed Sobel kernels;
- forms a gradient-magnitude texture cue;
- concatenates the texture cue with normalized feature maps;
- applies convolutional QKV projections and multi-head attention;
- balances attention-derived features and texture features with a learnable parameter;
- refines the result with a feed-forward block and residual connection.

### Collaborative Feature Fusion

The current implementation uses `FFM` in `models/dnf_utils/gaf.py`. It receives texture and color features, applies channel-wise recalibration, performs convolutional interaction between the two branches, applies spatial attention, and aggregates the result with residual connections.

> **Implementation note:** The current public code uses some DNF-era class and file names (for example, `DNF`, `FFM`, and `dnf_utils`). These names are retained in the implementation and should not be interpreted as a claim that the project is the original DNF method. The paper terminology and implementation names are not yet fully unified in this snapshot.

## Repository Structure

```text
.
├── benchmarks/          # Dataset evaluation shell scripts
├── configs/             # Training and inference configurations
├── datasets/            # RAW dataset loading code
├── demos/               # Demo shell scripts
├── docs/                # Dataset, training, and demo notes
├── forwards/             # Training, testing, and inference forwards
├── models/
│   ├── dnf_model.py
│   └── dnf_utils/
│       ├── base.py
│       ├── ten.py        # Sobel-guided texture enhancement
│       └── gaf.py        # Texture–color feature fusion (FFM)
├── pretrained/           # Checkpoint directory
├── requirements.txt
└── runner.py
```

## Code and Reproducibility Status

This repository is being organized as the public implementation accompanying the CoRAW-Net paper. **The current GitHub snapshot is not yet a self-contained, ready-to-run release.** In particular, the training entry point imports helper modules from `utils/`, and the documented preprocessing workflow refers to scripts under `scripts/`; these directories are not currently present in the repository snapshot.

For this reason, the commands and configuration files should not yet be treated as a complete reproduction recipe. Before running experiments, please check that the missing helper and preprocessing files have been added, and verify that the configuration paths match your local dataset layout.

## Requirements

The supplied `requirements.txt` records the environment used by the current code snapshot, including:

- Python packages listed in `requirements.txt`;
- PyTorch 1.10.1 with CUDA 11.1 wheels;
- torchvision 0.11.2;
- CUDA-compatible NVIDIA GPU for model training and GPU evaluation.

The dependency versions are relatively old. A newer PyTorch/CUDA environment may require compatibility adjustments and has not been verified here.

## Datasets

CoRAW-Net is developed and evaluated with multiple low-light RAW image datasets. Please obtain each dataset from its official project page or repository and comply with the corresponding license and usage terms.

### Training and in-repository benchmarks

The current repository includes dataset loaders and benchmark scripts for:

- **SID Sony** — Bayer RAW data captured with Sony A7S2;
- **SID Fuji** — X-Trans RAW data captured with Fujifilm X-T2;
- **MCR** — paired RAW/RGB data.

Official resources:

- [Learning to See in the Dark (SID)](https://cchen156.github.io/SID.html)
- [Abandoning the Bayer-Filter to See in the Dark (MCR)](https://github.com/TCL-AILab/Abandon_Bayer-Filter_See_in_the_Dark)

The Sony configuration currently references a local data path in `configs/cvpr/sony/base.yaml`. Update this path and the dataset list-file locations before use. The SID Sony evaluation protocol excludes three misaligned scenes (10034, 10045, and 10172); consult [`docs/benchmark.md`](docs/benchmark.md) for the test-list details.

### ELD: Extreme Low-light Dataset

We additionally use the **Extreme Low-light Denoising (ELD) dataset** for cross-dataset generalization evaluation. ELD was introduced in the CVPR 2020 paper *A Physics-based Noise Formation Model for Extreme Low-light Raw Denoising* and further described in its TPAMI journal version, *Physics-based Noise Modeling for Extreme Low-light Photography*.

- **Official repository:** [Vandermode/ELD](https://github.com/Vandermode/ELD)
- **Dataset and pretrained-model downloads:** follow the links provided in the official ELD repository (Google Drive / Baidu Disk).
- **Capture settings:** the dataset covers four camera devices, three ISO settings (800, 1600, and 3200), and four low-light factors (x1, x10, x100, and x200). The original ELD paper does not use x1 and x10 in its reported evaluation.
- **Reference images:** image IDs 1, 6, 11, and 16 correspond to the long-exposure reference images. Please follow the official ELD evaluation protocol and the `ELDEvalDataset` implementation in the original ELD code when preparing the test set.

#### Zero-shot evaluation protocol

For the cross-dataset experiment reported with CoRAW-Net, the model is trained on SID Sony and then evaluated directly on ELD **without fine-tuning or additional training on ELD**. This is a zero-shot cross-dataset evaluation intended to examine transfer to a different dataset and capture conditions.

In the reported protocol, evaluation focuses on the x100 and x200 low-light factors. The ELD dataset is used as an external evaluation benchmark; it is not a training dataset for the SID-trained CoRAW-Net model.

> **Code availability note:** The current CoRAW-Net repository snapshot does not yet include a dedicated ELD dataset loader, ELD configuration, or ELD benchmark shell script. Therefore, the ELD results described above should not be interpreted as a one-command evaluation supported by the current checkout. Please refer to the official ELD repository for dataset preparation and evaluation details. An ELD-specific loader and benchmark script can be added in a future code update.

## Training and Evaluation

The repository includes a training entry point (`runner.py`), dataset-specific configuration files under `configs/`, and evaluation scripts under `benchmarks/`. However, because the helper and preprocessing directories mentioned above are absent from the current snapshot, end-to-end training and evaluation cannot be guaranteed from a fresh clone.

Once the complete source files are released and the environment and dataset paths are configured, the intended entry point is:

```bash
python runner.py -cfg <path-to-config>
```

For evaluation, inspect the relevant script under `benchmarks/` and its corresponding configuration before supplying a checkpoint. Do not assume that a checkpoint is included in this repository.

## Pretrained Models and Results

Pretrained checkpoints and quantitative result tables will be linked here after their availability and final values have been verified. No performance numbers are stated in this README to avoid reporting results that may not correspond to the exact code and evaluation protocol in this repository snapshot.

## Citation

If you use this work, please cite the CoRAW-Net paper. The final BibTeX entry will be added after the journal publication metadata is confirmed.

## Acknowledgements

This implementation builds on components and design ideas from the DNF framework:

- [DNF: Decouple and Feedback Network for Seeing in the Dark](https://github.com/Srameo/DNF)

Please also refer to the original dataset papers and repositories when using SID or MCR data.

## License

Please refer to the repository's [LICENSE](LICENSE) file. The upstream DNF components may be subject to their original license terms. Users should review the applicable licenses before redistribution or commercial use.
