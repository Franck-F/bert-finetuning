# BERT Fine-Tuning for Sentiment Analysis

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

This project demonstrates the application of **Transfer Learning** using **BERT** (Bidirectional Encoder Representations from Transformers) for high-accuracy text classification.

## Overview

The model is fine-tuned on the IMDb dataset to perform sentiment analysis (positive/negative classification). By leveraging a pre-trained BERT base model, we achieve state-of-the-art results with minimal additional training.

## Technologies

- **PyTorch**: Core deep learning framework.
- **Hugging Face Transformers**: For BERT architecture and pre-trained weights.
- **Datasets**: Efficient data loading and preprocessing.
- **BERT**: State-of-the-art encoder for NLP.

## Project Structure

- `src/data_processing.py`: IMDb dataset loading and BERT tokenization.
- `src/train.py`: Fine-tuning loop with AdamW and linear scheduler.
- `src/evaluate.py`: Evaluation metrics (Accuracy) and inference script.
- `models/`: Directory where the fine-tuned model and tokenizer are saved.

## Installation

Ensure you have [uv](https://github.com/astral-sh/uv) installed.

```bash
uv sync
```

## Usage

### Training

To start fine-tuning the model:

```bash
uv run src/train.py
```

### Evaluation & Inference

To evaluate the model and test with sample sentences:

```bash
uv run src/evaluate.py
```

## Results

The model achieves high accuracy on the IMDb test set after a few epochs of fine-tuning.

## License

This project is licensed under the MIT License.
