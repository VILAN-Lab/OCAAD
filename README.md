# <img src="assets/logo.png" alt="OCAAD logo" width="64" align="absmiddle"> OCAAD (IJCAI 2026)

OCAAD stands for Object-Centric Alignment and Anchor Distillation for Weakly Supervised Referring Expression Comprehension.

## Project structure

| Path | Contents |
| --- | --- |
| `config/` | RefCOCO, RefCOCO+, and RefCOCOg experiment configurations |
| `data/` | Data preparation and referring-expression utilities |
| `datasets/` | Dataset loading and preprocessing |
| `models/` | Language and visual encoders, network blocks, and WeakMCN |
| `EfficientSAM/` | EfficientSAM implementation and examples |
| `utils/DCN/` | Deformable convolution extension |
| `train.py` and `test.py` | Training and evaluation entry points |

## Installation

Use Linux with Python 3.10, CUDA 11.8, PyTorch 2.0.1, torchvision 0.15.2, and a compatible NVIDIA Apex build. Run the commands below from the project root after activating the environment. [NVIDIA Apex](https://github.com/NVIDIA/apex)

```bash
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import stanza; stanza.download('en')"
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_vectors_web_lg-2.1.0/en_vectors_web_lg-2.1.0.tar.gz
(cd utils/DCN && bash make.sh)
git clone https://github.com/facebookresearch/dinov2.git Dino/facebookresearch_dinov2_main
git -C Dino/facebookresearch_dinov2_main checkout b8931f7bf91576930313be2c6d6af376033b35f0
```

- Put the EfficientSAM ViT-Small checkpoint `efficient_sam_vits.pt` in `EfficientSAM/weights/`. [EfficientSAM checkpoints](https://github.com/yformer/EfficientSAM/tree/main/weights)
- Set `TRAIN.PRETRAIN_WEIGHT` to the path of the YOLOv3 checkpoint. [YOLOv3 checkpoint](https://drive.google.com/file/d/1nxVTx8Zv52VSO-ccHVFe2ggG0HbGnw9g/view?usp=sharing)

## Data preparation

Prepare the referring-expression annotations, COCO 2014 images, and segmentation masks. Update `DATA.ANN_PATH`, `DATA.IMAGE_PATH`, and `DATA.MASK_PATH` in the selected YAML file to match your machine. [SimREC data preparation](https://github.com/luogen1996/SimREC/blob/main/DATA_PRE_README.md)

```text
data/
├── anns/
│   ├── refcoco.json
│   ├── refcoco+.json
│   └── refcocog.json
├── images/
│   └── train2014/
└── masks/
    ├── refcoco/
    ├── refcoco+/
    └── refcocog/
```

## Training

Set `TRAIN.GPU` to the available GPU indices before running training. Choose the ViT-Small configuration for your dataset.

| Dataset | Configuration |
| --- | --- |
| RefCOCO | `config/refcoco_tuning_v2.yaml` |
| RefCOCO+ | `config/refcoco+_tuning_v2.yaml` |
| RefCOCOg | `config/refcocog_tuning_v2.yaml` |

```bash
python train.py --config config/refcoco_tuning_v2.yaml
```

## Evaluation

Use the configuration corresponding to the trained checkpoint.

```bash
python test.py --config config/refcoco_tuning_v2.yaml --eval-weights /path/to/checkpoint.pth
```

## Main Results

Precision@0.5 (%) on the RefCOCO benchmarks. The RefCOCOg validation split is val-g.

| Dataset | val | testA | testB | Checkpoint |
| --- | ---: | ---: | ---: | --- |
| RefCOCO | 70.79 | 73.17 | 63.69 | [Download](https://huggingface.co/Aadax/WeakMCN-IJCAI-checkpoints/resolve/main/refcoco-61674-det-best.pth?download=true) |
| RefCOCO+ | 55.02 | 59.99 | 45.02 | [Download](https://huggingface.co/Aadax/WeakMCN-IJCAI-checkpoints/resolve/main/refcoco-plus-28569-det-best.pth?download=true) |
| RefCOCOg | 56.85 | — | — | [Download](https://huggingface.co/Aadax/WeakMCN-IJCAI-checkpoints/resolve/main/refcocog-1688-det-best.pth?download=true) |

## Acknowledgments

We thank the authors of WeakMCN, RefCLIP, LaConvNet, SimREC, EfficientSAM, and DINOv2 for releasing their implementations. [WeakMCN](https://github.com/MRUIL/WeakMCN), [RefCLIP](https://github.com/kingthreestones/RefCLIP), [LaConvNet](https://github.com/luogen1996/LaConvNet), [SimREC](https://github.com/luogen1996/SimREC), [EfficientSAM](https://github.com/yformer/EfficientSAM), [DINOv2](https://github.com/facebookresearch/dinov2)
