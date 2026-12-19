# CoRAW-Net: Collaborative Color–Texture Modeling for Low-Light RAW Image Enhancement

## 📢 News

- **[December 2026]** Our paper, *CoRAW-Net: Collaborative Color–Texture Modeling for Low-Light RAW Image Enhancement*, has been officially published online in **Signal Processing: Image Communication**.
- **[December 2026]** The source code of CoRAW-Net is publicly available on GitHub.

## 📄 Publication

**CoRAW-Net: Collaborative Color–Texture Modeling for Low-Light RAW Image Enhancement**

**Authors:** Mengzhen Wang, Yinsu Chen, Longfei Han, Bing Zhang.

**Journal:** Signal Processing: Image Communication, Volume 151, Article 117826, 2027.

**DOI:** [10.1016/j.image.2026.117826](https://doi.org/10.1016/j.image.2026.117826)

**Paper:** [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0923596526003498)

---

## 🔍 Overview

Low-light RAW image enhancement is a challenging task due to severe noise, insufficient illumination, and the degradation of fine structural and chromatic information.

Existing RAW-based enhancement methods primarily focus on noise suppression and color reconstruction, often treating texture recovery as an implicit by-product of these processes. However, excessive denoising may lead to over-smoothed textures, while aggressive detail enhancement can introduce chromatic inconsistencies.

To address these limitations, we propose **CoRAW-Net**, a collaborative color–texture modeling framework for low-light RAW image enhancement.

Instead of treating texture recovery and color reconstruction as independent restoration operations, CoRAW-Net reformulates low-light RAW enhancement as an **attribute-oriented representation learning problem**.

Specifically, the proposed framework explicitly specializes shared features into two complementary representations:

- **Structural Texture Representation:** Focuses on recovering fine-grained structural details and high-frequency information.
- **Chromatic Representation:** Focuses on preserving color fidelity and chromatic consistency.

These two representations are subsequently re-coupled through a collaborative cross-attribute fusion mechanism, enabling complementary information exchange during RAW-to-sRGB reconstruction.

The central principle of CoRAW-Net is:

> **Decouple for Attribute Specialization and Re-couple for Collaborative Reconstruction.**

## ✨ Key Contributions

- **Attribute-Oriented Reformulation:** Reformulates RAW low-light enhancement from task-oriented restoration into collaborative attribute-level representation learning, explicitly modeling structural texture and chromatic information as complementary representations.

- **Cross-Attribute Collaborative Fusion:** Proposes a collaborative learning strategy that first specializes texture and chromatic representations and then explicitly re-couples them through cross-attribute interaction, enabling complementary structural–chromatic constraints.

- **Dual-Branch Architecture:** Designs a parallel dual-branch network with aligned upsampling and a shared encoder backbone. The chromatic decoder builds on an established baseline, while the texture branch introduces explicit structural priors.

- **Competitive Reconstruction and Transferability:** Demonstrates competitive reconstruction performance on SID-Sony, SID-Fuji, and MCR, with additional zero-shot cross-dataset evaluation on ELD.

## 🏗️ Methodology

CoRAW-Net consists of three major components.

### 1. Texture Enhancement Network (TEN)

The Texture Enhancement Network explicitly models structural information to improve texture representation learning.

Its main operations include:

- **Sobel-based Structural Priors:** Fixed Sobel operators extract horizontal and vertical gradient information to construct explicit texture cues.
- **Feature Integration:** Gradient-derived texture information is combined with learned feature representations.
- **QKV-based Attention:** Query, Key, and Value projections are used to capture texture-related feature dependencies.
- **Adaptive Feature Balancing:** A learnable parameter balances attention-derived features and gradient-based texture information.
- **Residual Refinement:** Feed-forward feature refinement and residual connections improve structural representation.

Implementation: `models/dnf_utils/ten.py`

### 2. Chromatic Representation Learning

The chromatic branch focuses on preserving color information and maintaining chromatic consistency during RAW-to-sRGB reconstruction.

It builds upon the chromatic modeling components inherited from the DNF framework, providing a reliable color-oriented representation pathway.

The chromatic decoder is an inherited component rather than a newly proposed module of CoRAW-Net.

### 3. Collaborative Cross-Attribute Fusion

The collaborative fusion mechanism integrates texture and chromatic representations to exploit their complementary characteristics.

The fusion implementation includes:

- Channel-wise feature recalibration.
- Convolutional cross-branch feature interaction.
- Spatial attention enhancement.
- Residual feature aggregation.

Implementation: `models/dnf_utils/gaf.py`

The current implementation uses the `FFM` module for feature fusion.

---

## 🗂️ Repository Structure

```text
CoRAW-Net/
│
├── benchmarks/
│   ├── mcr.sh
│   ├── sid_fuji.sh
│   └── sid_sony.sh
│
├── configs/
│   ├── cvpr/
│   │   ├── sony/
│   │   ├── fuji/
│   │   └── mcr/
│   └── inference/
│
├── datasets/
│   ├── MCR_dict_dataset.py
│   ├── SID_dict_dataset.py
│   ├── single_bayer_dict_dataset.py
│   └── __init__.py
│
├── demos/
│   ├── images_process.sh
│   ├── images_to_video.sh
│   └── video_process.sh
│
├── docs/
│   └── benchmark.md
│
├── forwards/
│   ├── dnf_forward.py
│   ├── single_stage_forward.py
│   └── __init__.py
│
├── models/
│   ├── dnf_model.py
│   ├── sid_model.py
│   ├── extra.py
│   ├── utils.py
│   └── dnf_utils/
│       ├── base.py
│       ├── ten.py
│       └── gaf.py
│
├── pretrained/
│
├── requirements.txt
├── runner.py
└── README.md
```

**Important:** Some original helper and preprocessing components referenced by the training and demo entry points (`utils/` and `scripts/`) are not included in the current public repository snapshot. The architecture and model implementations are available, but a complete fresh-clone reproduction workflow requires these additional components.

---

## ⚙️ Installation

### Requirements

The original implementation environment uses:

- Python environment compatible with the specified dependencies.
- PyTorch 1.10.1.
- torchvision 0.11.2.
- CUDA 11.1.
- NVIDIA GPU with CUDA support.

### Environment Setup

Clone the repository:

```bash
git clone https://github.com/chenyinsu/CoRAW-Net.git

cd CoRAW-Net
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

**Note:** The dependency versions correspond to the original development environment. Compatibility with newer PyTorch and CUDA versions has not been verified.

---

## 📚 Datasets

CoRAW-Net is evaluated on three low-light RAW image benchmark datasets: **SID-Sony, SID-Fuji, and MCR**.

Additionally, the ELD dataset is used for zero-shot cross-dataset generalization evaluation.

### 1. SID: See-in-the-Dark

**Original Paper:** Learning to See in the Dark (CVPR 2018).

**Official Website:** [https://cchen156.github.io/SID.html](https://cchen156.github.io/SID.html)

The SID dataset contains paired short-exposure RAW images and long-exposure reference images.

We conduct experiments on two camera configurations:

| Dataset  | Camera        | CFA Pattern  |
| -------- | ------------- | ------------ |
| SID-Sony | Sony A7S2     | Bayer (RGGB) |
| SID-Fuji | Fujifilm X-T2 | X-Trans      |

Dataset preparation and benchmark configurations are available in `configs/cvpr/`.

**Important Evaluation Note:**

For SID-Sony, three misaligned scenes (10034, 10045, and 10172) are excluded from the testing set to ensure consistency with the evaluation protocol used in the paper.

The corresponding test list, `Sony_new_test_list.txt`, and other dataset split files are available through the dataset preparation resources documented in [`docs/benchmark.md`](docs/benchmark.md).

### 2. MCR: Mono-Colored RAW Paired Dataset

**Original Paper:** Abandoning the Bayer-Filter to See in the Dark (CVPR 2022).

**Official Repository:**

[https://github.com/TCL-AILab/Abandon_Bayer-Filter_See_in_the_Dark](https://github.com/TCL-AILab/Abandon_Bayer-Filter_See_in_the_Dark)

MCR provides paired RAW and RGB data for evaluating low-light RAW enhancement.

The corresponding dataset configuration is:

```text
configs/cvpr/mcr/
```

### 3. ELD: Extreme Low-light Denoising Dataset

**Original Paper:** A Physics-based Noise Formation Model for Extreme Low-light Raw Denoising (CVPR 2020).

**Official Repository:**

[https://github.com/Vandermode/ELD](https://github.com/Vandermode/ELD)

ELD is used to investigate the cross-dataset generalization capability of CoRAW-Net.

The dataset covers four camera devices, three ISO settings (800, 1600, and 3200), and four low-light factors (x1, x10, x100, and x200).

#### Zero-Shot Cross-Dataset Evaluation

To evaluate generalization beyond the training dataset, we conduct a zero-shot experiment using the following protocol:

1. Train CoRAW-Net on the SID-Sony dataset.
2. Use the trained SID-Sony checkpoint directly for ELD evaluation.
3. Evaluate on ELD without additional training or fine-tuning.
4. Focus on the x100 and x200 low-light conditions.

**No ELD training samples or fine-tuning are used in this cross-dataset experiment.**

This experiment investigates whether the learned color–texture representations can generalize to different imaging conditions and external RAW data.

The reported results demonstrate promising cross-dataset transferability, with an overall PSNR of **28.67 dB** and SSIM of **0.8420**.

**Note:** The current public repository does not include a dedicated ELD dataset loader or an ELD-specific evaluation script. Please refer to the official ELD repository for dataset preparation and evaluation implementation.

---

## 🚀 Training and Evaluation

### Training

The project provides a training entry point through `runner.py` and dataset-specific configurations under `configs/`.

The intended training command is:

```bash
python runner.py -cfg configs/cvpr/sony/base.yaml
```

Other configurations can be selected according to the target dataset:

```text
configs/
└── cvpr/
    ├── sony/
    ├── fuji/
    └── mcr/
```

Before training, please ensure that:

- The required dataset files are correctly organized.
- Dataset paths in the YAML configurations are updated.
- Dataset split files are available.
- All required helper modules and preprocessing scripts are present.

### Evaluation

The repository provides benchmark shell scripts for SID-Sony, SID-Fuji, and MCR.

The intended evaluation commands are:

**SID-Sony**

```bash
bash benchmarks/sid_sony.sh <CHECKPOINT_PATH>
```

**SID-Fuji**

```bash
bash benchmarks/sid_fuji.sh <CHECKPOINT_PATH>
```

**MCR**

```bash
bash benchmarks/mcr.sh <CHECKPOINT_PATH>
```

`<CHECKPOINT_PATH>` represents the trained model checkpoint.

These scripts invoke the corresponding evaluation configurations through `runner.py`.

**Reproducibility Note:** The commands above describe the provided benchmark entry points. Successful execution from a fresh clone requires the complete runtime helper modules and properly prepared datasets. The current repository does not contain a dedicated downloadable CoRAW-Net checkpoint.

For additional dataset preparation and evaluation details, please refer to:

[`docs/benchmark.md`](docs/benchmark.md)

---

## 📊 Experimental Evaluation

We evaluate CoRAW-Net on three benchmark datasets:

- SID-Sony
- SID-Fuji
- MCR

The evaluation considers reconstruction quality, structural similarity, perceptual quality, and color fidelity.

In addition, extensive ablation studies and representation analyses investigate the effectiveness of explicit texture modeling and collaborative color–texture fusion.

### Cross-Dataset Generalization

The ELD experiments provide an additional evaluation of cross-dataset transferability.

The SID-Sony-trained model is directly evaluated on ELD without retraining or fine-tuning.

| Dataset | Training Data | Evaluation Data | Fine-tuning |     PSNR |   SSIM |
| ------- | ------------- | --------------- | ----------- | -------: | -----: |
| ELD     | SID-Sony      | ELD             | No          | 28.67 dB | 0.8420 |

The results demonstrate the potential of attribute-oriented collaborative representation learning for generalizing across different RAW imaging conditions.

For complete quantitative comparisons, ablation studies, and visual results, please refer to the published paper.

---

## 📝 Citation

If you find this work useful in your research, please consider citing our paper:

**BibTeX:**

```bibtex
@article{Wang2027CoRAWNet,
  title   = {CoRAW-Net: Collaborative Color-Texture Modeling
             for Low-Light RAW Image Enhancement},
  author  = {Wang, Mengzhen and Chen, Yinsu and
             Han, Longfei and Zhang, Bing},
  journal = {Signal Processing: Image Communication},
  volume  = {151},
  pages   = {117826},
  year    = {2027},
  doi     = {10.1016/j.image.2026.117826}
}
```

**DOI:** [https://doi.org/10.1016/j.image.2026.117826](https://doi.org/10.1016/j.image.2026.117826)

---

## 🙏 Acknowledgements

We sincerely acknowledge the authors of the following works and datasets for their valuable contributions to low-light RAW image enhancement research.

- **DNF:** Decouple and Feedback Network for Seeing in the Dark.
  [https://github.com/Srameo/DNF](https://github.com/Srameo/DNF)

- **SID:** Learning to See in the Dark.
  [https://cchen156.github.io/SID.html](https://cchen156.github.io/SID.html)

- **MCR:** Abandoning the Bayer-Filter to See in the Dark.
  [https://github.com/TCL-AILab/Abandon_Bayer-Filter_See_in_the_Dark](https://github.com/TCL-AILab/Abandon_Bayer-Filter_See_in_the_Dark)

- **ELD:** Extreme Low-light Denoising Dataset.
  [https://github.com/Vandermode/ELD](https://github.com/Vandermode/ELD)

We thank the original authors for making their research resources publicly available.

---

## 📜 License

Please refer to the repository's [LICENSE](LICENSE) file for licensing information.

Some components are derived from or adapted from the DNF framework. Users should also review the corresponding upstream license terms before redistribution or commercial use.

---

## 📬 Contact

For questions about the implementation, experimental protocols, or research collaboration, please feel free to open a GitHub Issue or contact the authors through the corresponding publication.

**Thank you for your interest in CoRAW-Net!**

If you find our work helpful, please consider giving this repository a ⭐ on GitHub.

