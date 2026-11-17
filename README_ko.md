# AmoStem

AmoStem 은 Meta AI 의 [SAM 3 (Segment Anything Model 3)](https://github.com/facebookresearch/sam3)를 기반으로 한 토마토 줄기 amodal 인스턴스 분할 모델입니다. 영상과 텍스트 프롬프트 `stem`이 주어지면 SAM 3 가 보이는 줄기를 모두 찾고, AmoStem 이 줄기마다 잎과 열매 등에 가려진 부분까지 포함한 전체 마스크를 예측합니다. 잎 같은 다른 부류도 같은 방식으로 학습하면 그 부류 이름을 프롬프트로 넣어 찾을 수 있습니다. 학습과 예측 모두 영상과 텍스트 프롬프트에서 시작해 끝까지 한 번에 진행됩니다.

SAM 3 가중치 파일을 다운로드하려면 게이트된 SAM 3 모델 접근 권한이 있는 Hugging Face 계정이 필요합니다. 학습 전 `hf auth login`으로 로그인하여 토큰을 허용해야 가중치를 받을 수 있습니다. 내려받아 둔 SAM 3 체크포인트가 있다면 `--sam3-checkpoint`로 지정할 수도 있습니다.


## 설치

```bash
git clone https://github.com/chickencoin2/AmoStem.git
cd AmoStem

pip install -r requirements.txt
```

> **참고:** `requirements.txt`는 기본적으로 CUDA 12.6용 PyTorch를 설치합니다. 다른 CUDA 버전을 사용하는 경우 [PyTorch - Get Started](https://pytorch.org/get-started/locally/)를 참조하여 `--extra-index-url` 줄을 수정하세요.

CUDA GPU 가 필요합니다. 예측에는 8 GB, 학습에는 32 GB 이상의 GPU 메모리가 필요하며, `--freeze-sam3`로 학습하면 16 GB 이상이면 됩니다. 학습 중 SAM 3 손실이 Triton 커널을 빌드하므로 `gcc` 같은 C 컴파일러도 있어야 합니다.

## 데이터 형식

`data/`처럼 영상마다 같은 이름의 JSON 파일을 두며, 마스크는 COCO RLE 이고 `category`가 텍스트 프롬프트로 쓰입니다.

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

## 학습

```bash
python train.py --data data --out runs/amostem
```

`--data`에는 폴더를 여러 개 줄 수 있습니다. 뽑힌 인스턴스는 자기 `category`를 텍스트 프롬프트로 씁니다. 매 스텝 SAM 3 는 영상 속 그 부류의 보이는 마스크로 공식 SAM 3 검출 손실을 받고, amodal 경로는 뽑힌 인스턴스의 amodal 마스크로 학습합니다. SAM 3 의 모든 파라미터가 AmoStem 모듈과 함께 학습됩니다. `--freeze-sam3`를 주면 SAM 3 는 원래 가중치를 유지하고 검출 손실을 계산하지 않으며, AmoStem 모듈만 학습하므로 GPU 메모리가 덜 듭니다.

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--data` | | 영상과 어노테이션 파일이 있는 폴더 |
| `--out` | `runs/amostem` | 출력 폴더 |
| `--sam3-checkpoint` | | 로컬 SAM 3 체크포인트. 지정하지 않으면 Hugging Face 에서 받음 |
| `--iters` | `7000` | 학습 스텝 수 |
| `--batch` | `2` | 스텝당 인스턴스 수 |
| `--lr`, `--lr-end` | `1e-4`, `5e-5` | 학습률. 선형으로 감소 |
| `--warmup` | `500` | 학습률 선형 워밍업 스텝 수 |
| `--save-every` | `2000` | 체크포인트 저장 간격 |
| `--freeze-sam3` | | SAM 3 를 동결하고 AmoStem 모듈만 학습 |
| `--resume` | | `--out`의 `checkpoint.pt`에서 이어서 학습 |

출력 폴더에는 `--save-every` 스텝마다 `--resume`용 모델, 옵티마이저, 샘플러 상태를 담은 `checkpoint.pt`가, 학습이 끝나면 예측에 쓰는 모델 가중치와 학습한 부류 목록을 담은 `amostem.pt`가 저장됩니다.

## 예측

```bash
python predict.py --weights runs/amostem/amostem.pt --input data --out results --prompt stem
```

![예측 예시 1](image/example_1.jpg)

![예측 예시 2](image/example_2.jpg)

![예측 예시 3](image/example_3.jpg)

파이썬에서도 쓸 수 있습니다.

```python
import cv2
from amostem import load_amostem

net = load_amostem("runs/amostem/amostem.pt")
for det in net.predict(cv2.imread("data/0000.jpg"), "stem"):
    visible, amodal = det.visible, det.amodal_prob > 0.5
```

## 라이선스

이 프로젝트는 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)에 따라 배포되며, 다음은 예외입니다.

- SAM 3 는 Meta 가 [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE)로 배포합니다.

## 감사의 말

이 프로젝트는 Meta AI의 SAM 3 (Segment Anything Model 3)를 기반으로 구축되었습니다.

SAM 3를 사용하시는 경우 원본 논문을 인용해 주세요:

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

## 인용

AmoStem 을 연구에 사용하는 경우 현재 준비 중인 원고를 인용해 주시기 바랍니다. 아래에 제공된 인용 정보는 임시 정보이며 추후 업데이트될 예정입니다.

```bibtex
@article{amostem2026,
  title={Amodal Instance Segmentation of Greenhouse Tomato Stems},
  author={},
  journal={},
  year={2026},
  url={}
}
```
