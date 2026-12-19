# Two Heads Are Enough: DualU-Net, a Fast and Efficient Architecture for Cell Classification and Segmentation

DualU-Net is a multi-task deep learning model for nuclei segmentation and classification. It employs a dual-decoder design that predicts both pixel-wise segmentation maps and Gaussian-based centroid density maps, enabling fast and accurate instance segmentation in histopathological images.

[Read the MIDL25 paper (Oral Presentation)](https://openreview.net/forum?id=lK0CklgxQd)

![DualU-Net Architecture](docs/esquema_ex.jpg)

> **Note**: This repository is under active development. Please anticipate frequent changes.

## Datasets

DualU-Net has been evaluated on several public datasets:

- **PanNuke**: A dataset for tissue and nuclei segmentation in histopathology.  [Link](https://arxiv.org/abs/2003.10778)
- **CoNSeP**: A colorectal cancer nuclei segmentation dataset.  [Link](https://github.com/vqdang/hover_net)

## Results and Checkpoints

Dice scores follow [Table 1 of the MIDL paper](https://proceedings.mlr.press/v301/anglada-rotger26a.html). PanNuke scores are averages across three test folds.

| Dataset  | Encoder              | Detection F1 | Classification F1 | Dice  | Checkpoint Link |
|----------|----------------------|-------------|------------------|-------|----------------|
| CoNSeP   | ResNeXt50_32x4d      | 0.72        | 0.56             | 0.77  | [Download](https://drive.google.com/file/d/1v10hZvHK51V2u7QdqW5cU_EiLZ8KsvAv/view?usp=sharing) |
| CoNSeP   | ConvNeXt_base        | 0.72        | 0.54             | 0.74  | [Download](https://drive.google.com/file/d/13KhPec60ctwBr7C-XjR1ah6H7cD800Q9/view?usp=sharing) |
| PanNuke  | ResNeXt50_32x4d      | 0.80        | 0.54             | 0.76  | [Download](https://drive.google.com/drive/folders/1vnAJgmoaRf0I2C9HVWl-vM4ClsMAhH9T?usp=drive_link) |
| PanNuke  | ConvNeXt_base        | 0.80        | 0.55             | 0.80  | [Download](https://drive.google.com/drive/folders/1shCvv29LDLxHygALOMqUIpfjIEAaaBhz?usp=sharing) |


### PanNuke Checkpoints Information

The provided **PanNuke** checkpoints are trained on one fold of the dataset, validated on another, and tested on the third. The naming convention of the checkpoints follows this pattern:

**`pannuke-combined-{encoder}-{train_fold}{val_fold}.pth`**

The two digits identify the training and validation folds, in that order. The remaining fold is the test set. For example, `pannuke-combined-convnext-base-31.pth` was trained on fold 3 and validated on fold 1. Evaluate it on fold 2.

#### ConvNeXt Base evaluation

Use [the corrected centroid decoder](https://github.com/davidanglada/DualU-Net/commit/7e2797d86ac43cadd03ab8c5eb4780ee6d3b20a9) or a later version. For a 256 × 256 input, both output maps should be 256 × 256. The existing weights work without modification.

We re-evaluated the following rotation on all 7,901 PanNuke images using a local evaluation adapter and the repository's post-processing and scoring functions. Each test fold contributes equally to the mean.

| Checkpoint | Test fold | Images | Detection F1 | Macro classification F1 | Dice |
|---|---:|---:|---:|---:|---:|
| `pannuke-combined-convnext-base-23.pth` | 1 | 2,656 | 0.8006 | 0.5679 | 0.8110 |
| `pannuke-combined-convnext-base-31.pth` | 2 | 2,523 | 0.7975 | 0.5533 | 0.7828 |
| `pannuke-combined-convnext-base-12.pth` | 3 | 2,722 | 0.7890 | 0.5296 | 0.8038 |
| **Mean** | | | **0.7957** | **0.5502** | **0.7992** |

The bundled [evaluation config](configs/config_eval.yaml) defaults to CoNSeP and ResNeXt. For PanNuke, set `dataset.test.name` to `pannuke`, use the corresponding integer test fold, and update the dataset and checkpoint paths. Set `dataset.test.num_classes` and `model.classes_s` to 5, `model.classes_c` to 1, and `model.encoder_name` to `convnext_base`. The model builder adds the background channel.

We used ImageNet normalization, an h-maxima threshold of 0.15 and a matching radius of 12 pixels. Classification F1 is the mean of the five class F1 scores. Dice is the mean per-image binary Dice after watershed (`hn_dice`), including the dataset loader's placeholder masks for images without valid annotations.

### CoNSeP Checkpoints Information

For **CoNSeP**, the checkpoint follows a simpler naming convention:

**`consep-combined-{encoder}.pth`**

- **`{encoder}`**: Specifies the encoder used in the model (e.g., `convnext`).

For example:
  
  **`consep-combined.pth`**  
  - *Trained on the Train CoNSeP dataset* 
  - *Uses a combined training approach*



## Installation

1. **Clone** this repository:
   ```bash
   git clone https://github.com/davidanglada/DualU-Net.git
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv dualunet-env
   source dualunet-env/bin/activate 
   ```

3. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Basic Usage

### 1. Project Structure

```
DualU-Net/
├── dual_unet/                         # Main module containing core functionalities
│   ├── datasets/                      # Dataset building from COCO, transforms and augmentation
│   ├── eval/                          # Detection and segmentation evaluation functions.
│   ├── models/                        # Contains model architectures and related utilities
│   ├── utils/                         # Contains utility functions
│   ├── __init__.py                    # Initialization file for the dual_unet module
│   └── engine.py                      # Train and evaluation functions
├── configs/                           # Configuration files
│   ├── train_config.yaml              # Configuration file for training
│   ├── eval_config.yaml               # Configuration file for evaluation
├── eval.py                            # Script for evaluating the model
├── train.py                           # Script for training the model
├── requirements.txt                   # List of required Python packages
└── README.md                          # Project documentation
```

Below are the basic commands to get you started with DualU-Net.

### 2. Training

```bash
python train.py --config configs/config_train.yaml
```

### 3. Evaluation

```bash
python eval.py --config configs/config_eval.yaml
```

### 4. Inference

```bash
python inference.py --config configs/config_inference.yaml
```

## Citation
If you find this work helpful in your research, please consider citing us:
```bash
   @inproceedings{
      anglada-rotger2025two,
      title={Two Heads Are Enough: DualU-Net, a Fast and Efficient Architecture for Nuclei Instance Segmentation},
      author={David Anglada-Rotger and Berta Jansat and Ferran Marques and Montse Pard{\`a}s},
      booktitle={Medical Imaging with Deep Learning},
      year={2025},
      url={https://openreview.net/forum?id=lK0CklgxQd}
      }
```

## License
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

This project (all code and non-code assets) is released under the  
[Creative Commons Attribution – NonCommercial 4.0 International License](LICENSE).
