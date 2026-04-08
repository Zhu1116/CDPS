# Coupled Diffusion Posterior Sampling for Unsupervised Hyperspectral and Multispectral Images Fusion

This is the official pytorch code for "**Coupled Diffusion Posterior Sampling for Unsupervised Hyperspectral and Multispectral Images Fusion**", which has been accepted by TIP2025.

## Author

**Yang Xu; Jian Zhu; Danfeng Hong; Zhihui Wei; Zebin Wu**

## Requirements 

1. Environment setup

```shell
conda create -n cdps python=3.9
conda activate cdps
```

2. Requirements installation

```shell
pip install -r requirements.txt
```

## Quick Start 

```bash
python sample_subspace.py --rank 8
```

## Sample on Your Own Data

### Train

refer to [CDPS-train](https://github.com/Zhu1116/CDPS-train) to train the spatial and spectral networks

### Sample

1. Place the `cave.mat` file into the `data` folder. This file should contain the following keys: `LRHSI`, `HRMSI`, and optionally `HRHSI`.

2. Copy the pretrained model file `ema_0.9999_030000.pt` from the training project [CDPS-train](https://github.com/Zhu1116/CDPS-train) `spatial_train_result/cave/` to the `ckpt/cave/` directory of the current project, and rename it to `spa.pt`. Meanwhile, copy the corresponding spectral model file from `spectral_train_result/cave/` to the `ckpt/cave/` directory, and rename it to `spe.pt`.

3. Modify line 37 in `sample_subspace.py` to use `"cave"`, then run:

   ```bash
   python sample_subspace.py --rank 8
   ```

## Acknowledge

Some of the codes are built upon [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).

