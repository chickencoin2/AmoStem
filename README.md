# AmoStem

AmoStem is an amodal instance segmentation model for tomato stems, built on [SAM 3 (Segment Anything Model 3)](https://github.com/facebookresearch/sam3) from Meta AI. Given an image and the text prompt `stem`, SAM 3 finds every visible stem, and AmoStem then predicts for each stem the full mask including the parts hidden behind leaves and fruits. Other categories such as leaves can be trained in the same way and found with their own prompt. Training and prediction both run end to end from the image and the text prompt.

Downloading the SAM 3 model weights requires a Hugging Face account with access granted to the gated SAM 3 model. Log in and authorize a token with `hf auth login` before training, otherwise the weights cannot be downloaded. A local copy of the SAM 3 checkpoint can be given with `--sam3-checkpoint` instead.


## Installation

```bash
git clone https://github.com/chickencoin2/AmoStem.git
cd AmoStem

pip install -r requirements.txt
```

> **Note:** `requirements.txt` installs PyTorch with CUDA 12.6 support by default. For other CUDA versions, see [PyTorch - Get Started](https://pytorch.org/get-started/locally/) and modify the `--extra-index-url` line accordingly.

A CUDA GPU is required. Prediction needs at least 8 GB of GPU memory and training at least 32 GB, or at least 16 GB with `--freeze-sam3`. Training also needs a C compiler such as `gcc`, because the SAM 3 loss builds Triton kernels.

## Data format

As in `data/`, each image has a JSON file of the same name, with masks in COCO RLE and `category` used as the text prompt.

```json
{
  "image": "0000.jpg",
  "height": 720,
  "width": 1280,
  "instances": [
    {
      "category": "stem",
      "visible": {"size": [720, 1280], "counts": "..."},
      "amodal": {"size": [720, 1280], "counts": "..."}
    }
  ],
  "complete": true
}
```

## Training

```bash
python train.py --data data --out runs/amostem
```

`--data` accepts several folders. Each drawn instance uses its `category` as the text prompt. In every step SAM 3 is trained with the official SAM 3 detection loss on the visible masks of that category in the image, and the amodal path is trained on the amodal mask of the drawn instance. All SAM 3 parameters are trained together with the AmoStem modules. With `--freeze-sam3`, SAM 3 keeps its original weights and the detection loss is skipped, so only the AmoStem modules are trained and less GPU memory is needed.

| Option | Default | Description |
|---|---|---|
| `--data` | | Folders of images and annotation files |
| `--out` | `runs/amostem` | Output folder |
| `--sam3-checkpoint` | | Local SAM 3 checkpoint. Downloaded from Hugging Face when omitted |
| `--iters` | `7000` | Training steps |
| `--batch` | `2` | Instances per step |
| `--lr`, `--lr-end` | `1e-4`, `5e-5` | Learning rate, decayed linearly |
| `--warmup` | `500` | Linear warmup steps |
| `--save-every` | `2000` | Checkpoint interval |
| `--freeze-sam3` | | Keep SAM 3 frozen and train only the AmoStem modules |
| `--resume` | | Resume from `checkpoint.pt` in `--out` |

The output folder receives `checkpoint.pt` every `--save-every` steps, which holds the model, optimizer and sampler state for `--resume`, and `amostem.pt` at the end, which holds the model weights used for prediction and the list of trained categories.

## Prediction

```bash
python predict.py --weights runs/amostem/amostem.pt --input data --out results --prompt stem
```

![Prediction example 1](image/example_1.jpg)

![Prediction example 2](image/example_2.jpg)

![Prediction example 3](image/example_3.jpg)

The model can also be used from Python.

```python
import cv2
from amostem import load_amostem

net = load_amostem("runs/amostem/amostem.pt")
for det in net.predict(cv2.imread("data/0000.jpg"), "stem"):
    visible, amodal = det.visible, det.amodal_prob > 0.5
```

## License

This project is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), with the following exception.

- SAM 3 is distributed by Meta under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE).

## Acknowledgements

This project is built on top of **SAM 3 (Segment Anything Model 3)** by Meta AI.

If you use SAM 3, please cite the original work:

```bibtex
@misc{carion2025sam3segmentconcepts,
  title={SAM 3: Segment Anything with Concepts},
  author={Nicolas Carion and Laura Gustafson and Yuan-Ting Hu and Shoubhik Debnath and Ronghang Hu and Didac Suris and Chaitanya Ryali and Kalyan Vasudev Alwala and Haitham Khedr and Andrew Huang and Jie Lei and Tengyu Ma and Baishan Guo and Arpit Kalla and Markus Marks and Joseph Greer and Meng Wang and Peize Sun and Roman Rädle and Triantafyllos Afouras and Effrosyni Mavroudi and Katherine Xu and Tsung-Han Wu and Yu Zhou and Liliane Momeni and Rishi Hazra and Shuangrui Ding and Sagar Vaze and Francois Porcher and Feng Li and Siyuan Li and Aishwarya Kamath and Ho Kei Cheng and Piotr Dollár and Nikhila Ravi and Kate Saenko and Pengchuan Zhang and Christoph Feichtenhofer},
  year={2025},
  eprint={2511.16719},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2511.16719},
}
```

## Citation

If you use AmoStem in your research, please cite our manuscript currently under preparation. The citation information below is a temporary placeholder and will be updated with the formal publication details.

```bibtex
@article{amostem2026,
  title={Amodal Instance Segmentation of Greenhouse Tomato Stems},
  author={},
  journal={},
  year={2026},
  url={}
}
```
