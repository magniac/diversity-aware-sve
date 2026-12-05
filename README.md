# Diversity-Aware Singular Value Ensembles

Research extension of [Singular Value Ensembles (SVE)](https://github.com/moturkoglu/Singular-Value-Ensemble), introduced in *[Quantifying the Uncertainty of Foundation Models with Singular Value Ensembles](https://arxiv.org/abs/2601.22068)* (Turkoglu et al., ICML 2026).

**Stanford CS230 (Fall 2026)** · CIFAR-100 · DINO ViT-S/16 · four ensemble members

> This is **not** the official SVE repository. The original architecture and implementation are due to Turkoglu and collaborators. This repository explores diversity-regularized training, evaluation, and statistical comparisons built on that implementation.

## Research question

Can encouraging predictive disagreement between parameter-efficient ensemble members improve uncertainty estimation without sacrificing predictive quality?

Our experiments study (1) difficulty-weighted mutual-information regularization, (2) how normalizing difficulty weights changes the strength of regularization during training, and (3) the interaction between diversity and **logit versus probability averaging**.

## Method

For member probabilities \(p_m(\cdot\mid x)=\operatorname{softmax}(z_m(x))\), predictive disagreement is measured by

$$
I(x)=H\!\left(\frac{1}{M}\sum_{m=1}^{M}p_m(\cdot\mid x)\right)
-\frac{1}{M}\sum_{m=1}^{M}H(p_m(\cdot\mid x)).
$$

We add a difficulty-weighted diversity reward to the standard training objective:

$$
\mathcal L=\mathcal L_{\mathrm{CE}}-\lambda_t\frac{1}{B}\sum_{i=1}^{B}w(x_i)I(x_i).
$$

We compare difficulty computed from **mean member probabilities** versus the **softmax of mean member logits**. Under unit-mean batch normalization, with \(\gamma=2\),

$$
w(x_i)=\frac{d(x_i)^2}{\frac{1}{B}\sum_j d(x_j)^2}.
$$

Difficulty-derived weights are detached from the gradient in the unit-normalized implementation. The diversity coefficient \(\lambda_t\) is ramped up during training.

## Experimental setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-100 |
| Backbone | Pretrained DINO ViT-S/16 |
| Ensemble members | 4 |
| Trainable parameters | 393,616 |
| Training subset | 20,000 examples |
| Validation set | 5,000 examples |
| Test set | 10,000 examples |
| Training | 10 epochs; batch size 16; seed 42 |
| Primary ensemble prediction | Softmax of mean logits |

### Validation results

Results below are **unscaled**, on the same 5,000-image validation set. They are from one training seed per configuration.

| Metric | Baseline SVE | Unit-mean, probability difficulty | Unit-mean, logit difficulty |
|---|---:|---:|---:|
| Logit-averaged accuracy ↑ | 82.14% | **82.54%** | 82.46% |
| Probability-averaged accuracy ↑ | 82.14% | 81.40% | **81.82%** |
| Mean member accuracy ↑ | **82.13%** | 77.38% | 78.59% |
| Mean predictive MI (nats) | 0.00372 | **0.16895** | 0.14054 |
| Pairwise member-error correlation ↓ | 0.92784 | 0.77596 | **0.76479** |
| MI failure AUROC, logit aggregation ↑ | 0.84627 | 0.84338 | **0.84700** |
| MI risk–coverage AUC, logit aggregation ↓ | 0.04846 | 0.04854 | **0.04771** |

Unit-mean normalization greatly increases disagreement, but individual-member accuracy declines. The two ensemble aggregation rules behave differently under strong diversity regularization: their accuracy gap is 1.14 percentage points with probability-based difficulty, narrowing to 0.64 points with logit-based difficulty.

In a **paired bootstrap** (2,000 validation-example resamples), logit-based versus probability-based difficulty improved probability-averaged accuracy by 0.42 percentage points (95% percentile CI: +0.04 to +0.78 points). Its differences in **logit-averaged** accuracy, MI failure AUROC, and MI risk–coverage AUC all had intervals crossing zero. These intervals **do not** reflect variability across training seeds or hyperparameter selection.

**Takeaway:** Larger predictive MI alone does not establish better uncertainty quality. Ensemble aggregation and the definition of example difficulty both matter.

## Setup

\`\`\`bash
git clone https://github.com/magniac/diversity-aware-sve.git
cd diversity-aware-sve
pip install -r requirements.txt
\`\`\`

The pretrained DINO backbone and CIFAR-100 dataset are downloaded as needed.

## Reproducing the main experiments

**Baseline:**

\`\`\`bash
python train_resumable.py --dataset cifar100 --epochs 10 --warmup_epochs 2 \
  --n_members 4 --batch_size 16 --max_train_samples 20000 \
  --num_workers 0 --out checkpoints/baseline_20k_10ep
\`\`\`

**Unit-normalized probability-based difficulty:**

\`\`\`bash
python train_diversity_adaptive_resumable.py --dataset cifar100 \
  --epochs 10 --warmup_epochs 2 --n_members 4 --batch_size 16 \
  --max_train_samples 20000 --num_workers 0 --lambda_div 1.0 \
  --div_warmup_fraction 0.5 --difficulty_gamma 2.0 \
  --weight_mode batch_unit \
  --out checkpoints/diversity_20k_10ep_batch_unit
\`\`\`

**Unit-normalized logit-based difficulty:**

\`\`\`bash
python train_diversity_logit_difficulty_resumable.py --dataset cifar100 \
  --epochs 10 --warmup_epochs 2 --n_members 4 --batch_size 16 \
  --max_train_samples 20000 --num_workers 0 --lambda_div 1.0 \
  --div_warmup_fraction 0.5 --difficulty_gamma 2.0 \
  --weight_mode batch_unit --difficulty_source logit \
  --out checkpoints/diversity_20k_10ep_batch_unit_logitdifficulty
\`\`\`

**Evaluate both logit- and probability-averaged predictions:**

\`\`\`bash
python evaluate_sve_diversity.py \
  --baseline checkpoints/baseline_20k_10ep/sve_cifar100_M4.pth \
  --diversity checkpoints/diversity_20k_10ep_batch_unit/sve_cifar100_M4.pth \
  --split val --max_train_samples 20000 --batch_size 16 --num_workers 0 \
  --out evaluation/20k_batch_unit_dual_aggregation
\`\`\`

**Paired bootstrap comparison** (run the evaluator for each model first):

\`\`\`bash
python bootstrap_sve_aggregation.py \
  --prob-difficulty evaluation/20k_batch_unit_dual_aggregation/val_examples.csv \
  --logit-difficulty evaluation/20k_batch_unit_logitdifficulty_dual/val_examples.csv \
  --n-boot 2000 --out evaluation/batch_unit_bootstrap
\`\`\`

Other experimental trainers (`train_diversity*.py`) record earlier regularization and weighting ablations. Checkpoints, datasets, and generated evaluation directories are excluded from Git.

## Limitations

Experiments use a single training seed and one dataset/model configuration. Differences in uncertainty ranking are small and inconclusive under validation-example resampling; training-seed variability has not been measured. Predictive MI is computed from member probabilities, including when the final ensemble prediction uses logit averaging.

## Original work and attribution

This repository retains and extends code from:

> Turkoglu, M. O., Mühlematter, D. J., Becker, A., Schindler, K., and Aasen, H. (2026). *Quantifying the Uncertainty of Foundation Models with Singular Value Ensembles*. ICML 2026. [Paper](https://arxiv.org/abs/2601.22068) · [Original repository](https://github.com/moturkoglu/Singular-Value-Ensemble)

Please credit the original authors for the SVE method and implementation.
