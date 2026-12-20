# AES: Adaptive Exact Scoring on Subgraphs

Official implementation of **AES (Adaptive Exact Scoring on Subgraphs)** for targeted structural poisoning attacks on semi-supervised node classification.

## Overview

AES combines coarse gradient screening, adaptive candidate sizing, and batched exact scoring on local subgraphs with true-degree normalization and boundary neighbor compensation. It evaluates poisoning effectiveness and stealthiness on an undefended GCN victim using three metrics:

- **ASR-P (%)**: Attack Success Rate under Poisoning
- **Margin**: Classification margin on the retrained victim model
- **DAC**: Degree Assortativity Change

## Environment

The experiments in the paper were conducted with:
- Python 3.12.3
- PyTorch 2.8.0 (CUDA 12.8)
- DeepRobust 0.2.11
- PyTorch Geometric

Install dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

All five benchmark datasets are automatically downloaded on the first run into `./data/`:
- `cora`, `citeseer`, `polblogs`, `cora_ml` (via DeepRobust)
- `actor` (via PyTorch Geometric)

## Usage

Run AES across all five benchmark datasets and five random seeds with the default hyperparameters (`h=2`, `beta=0.3`):

```bash
python aes.py
```

Run on specific datasets or seeds:

```bash
python aes.py --datasets cora citeseer --seeds 0 1 2 3 4
```

Run hyperparameter sensitivity (`h`, `beta`) or the `AES-noExact` ablation variant:

```bash
python aes.py --khop 2 --beta 0.3
python aes.py --no-exact
```

## License

This project is released under the MIT License.
