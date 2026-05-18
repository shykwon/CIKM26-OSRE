# OSRE

Reference implementation of OSRE for Variable Subset Forecasting.

## Layout

```
.
├── LICENSE
├── README.md
├── requirements.txt
├── baseline/
├── osre/
└── scripts/
    ├── generate_training_data.py
    ├── train.py
    ├── train_backbone_only.py
    ├── evaluate_fixed_per_iter.py
    └── ig_attribution.py
```

## Install

Tested on Python 3.8 + CUDA 12.1 (GTX 1080 Ti / sm_61).

```bash
conda create -n tslib_env python=3.8 -y && conda activate tslib_env
pip install -r requirements.txt
```

## Data

```bash
mkdir -p data/solar/raw && cp <solar.txt> data/solar/raw/
python scripts/generate_training_data.py \
  --ds_name SOLAR \
  --dataset_filename data/solar/raw/solar.txt \
  --output_dir data/solar/
```

## Train

```bash
python scripts/train.py --data_dir data/solar --dataset solar --seed 0 \
  --head_type mtgnn --miss_loss_weight 0.5 \
  --max_mask_ratio 0.85 --warmup_epochs 10 --ramp_epochs 5 \
  --epochs 100 --patience 15

python scripts/train_backbone_only.py --data_dir data/solar --dataset solar --seed 0 \
  --head_type mtgnn --mask_mode warmup \
  --max_mask_ratio 0.85 --warmup_epochs 10 --ramp_epochs 5 \
  --epochs 100 --patience 15
```

## Evaluate

```bash
python scripts/evaluate_fixed_per_iter.py logs/<run_dir> \
  --missing_rate 0.85 --n_samples 100 --batch_size 256
```

## Attribution

`baseline/` and `scripts/generate_training_data.py` are derived from
vida-vsf (Apache License 2.0). See `LICENSE`.
