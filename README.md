# Vietnamese-Chinese NMT

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Unspecified-lightgrey)](#license)
[![Build Status](https://img.shields.io/badge/build-manual-brightgreen)](#usage)

## Project Overview

Mô hình dịch máy song ngữ Trung-Việt sử dụng kiến trúc Seq2Seq GRU với cơ chế attention và beam search để dịch câu tiếng Trung sang tiếng Việt. Dự án hỗ trợ huấn luyện, đánh giá BLEU, và tạo file đầu ra `submission.csv` cho bài toán dịch máy.

### Key Features

- Kiến trúc encoder-decoder GRU với attention
- Tokenization bằng SentencePiece (BPE)
- Optimizer SAM và kỹ thuật R-Drop cho huấn luyện ổn định
- Evaluation bằng BLEU và beam search inference
- Hỗ trợ tạo submission ZIP
- Cấu hình mô hình và dữ liệu dễ chỉnh sửa qua file `configs/`

## Project Structure

```text
Vietnamese-Chinese-NMT/
├── configs/
│   ├── config.yaml
│   └── model_config.yaml
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── tokenizer.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── my_model.py
│   │   └── backbones/
│   │       ├── __init__.py
│   │       └── attention.py
│   ├── trainers/
│   │   ├── __init__.py
│   │   ├── evaluator.py
│   │   ├── optimizer.py
│   │   └── trainer.py
│   └── utils/
│       ├── __init__.py
│       ├── helpers.py
│       └── metrics.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── Dockerfile
└── tests/
    ├── conftest.py
    ├── test_data_pipeline.py
    ├── test_model_components.py
    └── test_training_and_inference.py
```

## Installation & Prerequisites

### Python virtual environment

```bash
cd /AIClub_NAS/core_baotg/phong/Vietnamese-Chinese-NMT
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Docker

```bash
docker build -t vn-zh-nmt .
```

> Docker image sử dụng `pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime`.

## Usage

### Data preparation

Đặt dữ liệu vào các file sau:

- `dataset/train/train.zh` — câu tiếng Trung cho huấn luyện
- `dataset/train/train.vi` — câu tiếng Việt tương ứng
- `dataset/test/test.zh` — câu tiếng Trung để dịch

Nếu cần thay đổi đường dẫn, chỉnh `src/config.py` hoặc nội dung `configs/config.yaml`.

### Training

```bash
source venv/bin/activate
python train.py
```

`train.py` sẽ:

- đọc dữ liệu và tạo tokenizer SentencePiece
- xây dựng mô hình encoder-decoder GRU với attention
- huấn luyện bằng SAM optimizer và R-Drop
- lưu model tốt nhất vào `checkpoints/best_model.pt`

### Evaluation

```bash
source venv/bin/activate
python evaluate.py
```

`evaluate.py` sẽ tải checkpoint từ `checkpoints/best_model.pt`, tạo tokenizer, và dịch `dataset/test/test.zh` sang `submission.csv`.

### Inference

```bash
source venv/bin/activate
python predict.py
```

Trong `predict.py`, bạn có thể gọi hàm `predict(text)` để dịch một câu tiếng Trung nhỏ.

### Docker run

```bash
docker run --rm -v $(pwd):/app vn-zh-nmt
```

Docker container sẽ chạy `python train.py` theo mặc định.

## Configuration

- `configs/config.yaml` chứa đường dẫn dữ liệu và thư mục lưu checkpoint
- `configs/model_config.yaml` chứa siêu tham số mô hình
- `src/config.py` định nghĩa hằng số dùng trực tiếp trong mã nguồn

## Author & License

- Author: `core_baotg` / `phong`
- GitHub: cập nhật theo profile người dùng
- License: Chưa xác định trong repo. Nếu cần, thêm file `LICENSE` với MIT hoặc Apache 2.0.
