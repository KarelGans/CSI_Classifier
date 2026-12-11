# WiFi CSI activity recognition: methods summary (member: karel)

A compact record of everything tried so far, what worked, what did not, and why. Read it before
starting a new idea so you do not repeat a finished experiment. 

## 1. Task and constraints

- Input: one 4.8 s window of WiFi CSI amplitude (480 time steps at 100 Hz). Output: one of 5
  activities: 0 jumping, 1 running, 2 seated breathing, 3 walking, 4 waving.
- Metric: macro-F1, the unweighted mean of the five per-class F1 scores. Every class counts
  equally, so the weakest class (running) costs the most.
- 9,425 labelled training windows from only 6 users, each recorded in their own room. The
  2,619 unlabelled test windows come from **new people in new rooms**.
- Hard constraints:
  - **At most 15,000,000 parameters for the whole inference model**, trainable plus frozen.
    Ensemble members add up. So the final model is trained on all 6 users (one model per
    member); the 6 fold models are only for validation, since together they would count six
    times.

## 2. Validation

- **Leave-one-user-out CV, 6 folds** (fold k holds out user u(k+1)). A held-out user is also an
  unseen room, so this matches the test situation.
- The number used for every decision is the **pooled out-of-fold macro-F1**: one F1 over all
  9,425 out-of-fold predictions, not the mean of per-user scores.
- Also reported:
  - per-user F1;
  - running F1;
  - a "test-weighted" F1 that reweights out-of-fold windows so that 84.6% come from the
    56-column device, the share of that input format among the test windows. This uses only
    the zero-padding layout of the inputs, never labels or predictions.
- **Noise level:** runs that differ only in seed spread about ±0.004 (up to 0.012 on half the
  users). Treat CV gains under about 0.01 as noise unless they repeat.
- **Never pick a checkpoint or stop epoch on the held-out user's own score.** It looks about
  0.005 better only because it is the maximum of 30 noisy points. We train 30 epochs and use the
  last epoch (EMA weights).
- Choosing ensemble or soup members by CV overfits: a greedy soup scored 0.646 on all users
  but 0.619 when re-chosen with each user held out. Fix member rules in advance, or report
  the nested (held-out-user) estimate.

## 3. Data findings and preprocessing

| finding | what we do |
|---|---|
| Two device types: 56 or 232 valid columns, the rest zero padding (56-column windows: 73% of training) | one common layout for both |
| The columns are **4 antenna links side by side** (4 x 14 or 4 x 58 subcarriers; correlation drops to ~0 at link boundaries) | resample **each link separately** to 16 bins -> 4 x 16 = 64 columns |
| A static per-subcarrier offset (room + device fingerprint) dominates the signal | `norm: dynamic`: subtract each subcarrier's temporal mean, keeping only motion (+0.12 macro-F1 vs global z-score; adding the static part back hurts) |
| Short recordings miss up to 15 steps at the end | statistics on valid steps only, padding stays 0 |
| Walking is 51% of training; class mix about 10/13/13/51/13% (jump/run/seat/walk/wave) for every user | loss weights ~ class_freq^-0.5 |

The model input is a **time x subcarrier "image" of 480 x 128** (64 columns upsampled), fed
to an ImageNet-pretrained 2-D CNN.

## 4. Base recipe (reference model "C1", CV 0.625)

- Backbone: ConvNeXt-Femto (timm, ImageNet-1k), 4.83M params. Head lr 4e-4, backbone lr x 0.25.
- AdamW, weight decay 0.05, warm-up then cosine, 30 epochs.
- Regularisation: label smoothing 0.05, dropout, stochastic depth.
- EMA of weights (decay 0.998), and bfloat16.
- Augmentations, all label-preserving and on the GPU:
  - time: circular shift, stretch and crop, reversal;
  - links: shuffle and drop;
  - per link: subcarrier flip, zoom and shift;
  - smooth per-subcarrier gain, Gaussian noise, time and subcarrier masks;
  - mixup and time-cutmix.
- Test-time views: identity, time flip, subcarrier flip, both. 8 views (adding link reversal
  and per-link subcarrier flip, each also time-flipped) add about +0.003.

## 5. What worked (in order of discovery)

| change | effect on CV | notes |
|---|---|---|
| dynamic normalisation (remove static fingerprint) | +0.12 (1-D model) | the single largest gain |
| ImageNet-pretrained 2-D CNN on the time x subcarrier map | best family | ConvNeXt > ViT-Tiny, EfficientNet-B0, ResNet-18, InceptionTime, CNN-BiGRU, Doppler-spectrogram models |
| ConvNeXt-Nano (`convnext_nano.in12k_ft_in1k`, 14,953,205 params) instead of Femto | +0.008 | the largest ConvNeXt that fits 15M alone |
| link consistency (`link_consistency: 0.5`): two complementary halves of the links must predict like the full input | +0.006 on Femto; Nano + this = **R8A, 0.643** | |
| **same-activity cross-user blend** ("xpmix"): half of the windows are blended with a window of the same activity from another training user (mixing weight ~ Beta(1,1)) | +0.0085 on Femto, **+0.0165 on Nano: R10C = R8A + blend, CV 0.659**, test-weighted 0.674 | the only change that ever improved running (F1 0.34 -> 0.375) |
| **weight soups**: average the fold-k weights of runs that share a starting point | +0.003 to +0.009 over the best member, at one model's size; beats averaging the members' probabilities | see section 6 |
| user-adversarial head (DANN, weight 0.3) + backbone lr x1 | +0.013 together on Femto | not kept in the current best line: it does not combine with soups (section 6) |
| knowledge distillation from a 3-model blend (alpha 0.5, tau 2) | +0.008 on Nano alone, +0.002 on top of link consistency | small |

## 6. Weight soups: how to make them work

- A trained classifier head stays ~0.9 cosine-similar to its random initialisation, and the
  backbone adapts to that head. So **only runs with the same initial weights can be averaged**
  (same architecture, same init seed). Runs with different heads give a broken average.
- In our code, `experiment.init_seed` fixes the initial weights (fold k: init_seed + k) while
  `experiment.seed` changes the data order and augmentation. That makes several runs from one
  start.
- Members must also share the backbone learning-rate regime. A backbone-lr-x1 run averaged with
  a x0.25 run fails: 0.637 vs 0.649 for the probability ensemble.
- Results:
  - C1 + same-recipe partner 0.633 (members 0.625 / 0.624);
  - R8A + distilled Nano 0.6515 (members 0.643 / 0.640; their probability ensemble 0.643);
  - R8A + R10C 0.663.

## 7. What did not work (do not repeat without a new angle)

- **Input changes:**
  - 32 bins per link: +0.005 on Femto, nothing on stronger models.
  - 14 bins.
  - Subsampling the 232-column device to look like the 56-column one: -0.005.
  - Links as 4 channels: -0.069.
  - Time axis 2x or 0.5x.
  - Adding the frame difference as a channel: -0.026.
  - Adding the static (z-scored) signal: -0.031.
  - Phase-rotation augmentation: -0.014.
- **Domain generalisation:**
  - MixStyle: -0.011 on Femto, also negative on the 1-D model.
  - RandConv along subcarriers: -0.010.
  - LP-FT (frozen backbone for 3 epochs): -0.009.
  - WiSE-FT: monotone loss.
  - Balanced sampling per user: -0.008.
- **Backbones:** ConvNeXt-V2, ConvNeXt-Atto (4 x Atto is no better than 3 x Femto),
  overlapping-stem Femto, EdgeNeXt, TinyViT, MambaOut: all -0.005 to -0.022. Single-device
  "expert" models lose to one model trained on both devices.
- **Training knobs:** half lr, batch 32, label smoothing 0.2, class weights freq^-1,
  lighter or stronger augmentation, more dropout, no mixup, no time-warp: all within ±0.009.
- **Post-hoc class offsets / thresholds:** they help when fitted on all users and lose 0.006-0.036
  when fitted on 5 users and applied to the 6th. Users want opposite running offsets (+1.1 for
  u1, -0.85 for u3 in log-probability).
- **Early stopping at a common epoch:** at most +0.001 to +0.004 on average. Not used.
- **Larger models over 15M** (ConvNeXt-Small 49M): only +0.012 on 4 users, so the cap costs little.
- **CV-searched blends:** an exhaustive search of ~1,000 budget-legal blends gains ~0.005 over
  designed blends, about what picking the maximum of noisy scores gives by itself.

## 8. The open problem: running vs walking

- Running F1 is 0.30-0.375 in every model; recall is at most ~0.30, and about 540 of 1,250
  running windows are called walking.
- It is all-or-nothing per person. C1's running recall per held-out user is 0.86 / 0.19 / 0.02 /
  0.24 / 0.42 / 0.20: a new person's running looks like other people's walking.
- It is **not a threshold problem.** Offsets only add false positives (section 7).
- It is **not separable by cadence.** A step-rate estimate and the fluctuation spectrum give
  AUC 0.35-0.53 within a user. Motion above ~1.5 m/s aliases at 100 Hz.
- The only lever found so far is the same-activity cross-user blend (section 5). Raising its
  share from 50% to 80% of windows does not add more (interim, 3 of 6 users: 0.665 vs 0.668).

## 9. Current best models (pooled leave-one-user-out macro-F1, 4 test-time views)

| model | params | CV | notes |
|---|---|---|---|
| R10C: ConvNeXt-Nano + link consistency + cross-user blend | 14.95M | **0.659** | best single model; seed copies (same start, other data order) score 0.005-0.012 lower on users 1-3, so 0.659 is partly seed luck |
| soup R8A + R10C | 14.95M | 0.663 | best pair, chosen after the fact; the nested estimate for a CV-searched soup is 0.661 |
| soup R10C + 2 seed copies (rule fixed in advance) | 14.95M | interim 0.670 on users 1-3 (R10C alone 0.668) | final candidate; full 6-user result pending |
| R8A: ConvNeXt-Nano + link consistency | 14.95M | 0.643 | registry `karel-002` (0.645 with 8 views) |
| soup R8A + distilled Nano | 14.95M | 0.6515 | registry `karel-003` (0.651 with 8 views) |
| C1: ConvNeXt-Femto | 4.83M | 0.625 | registry `karel-001`; the reference recipe |

All final models are retrained on all 6 users with the same 30-epoch schedule and use the last
epoch. Soups of all-user models average the members' all-user weights.

## 10. Reproducing (in the code repository above)

```bash
scripts/train.sh configs/r10/r10c_nano_lc_xpmix.yaml --fold 0      # one CV fold (0..5)
scripts/train.sh configs/r10/r10c_nano_lc_xpmix.yaml --fold full   # the all-user model
python -m csi_har.soup --experiments A B C --name my_soup           # fold soups, scored like a run
python -m csi_har.soup --experiments A B C --name my_soup --runs full --full-runs full_s42 ...
python -m csi_har.soup_search --pool A B C ... --nested             # greedy soup + honest estimate
python -m csi_har.export --members my_soup/full_s42 --tta identity time_flip freq_flip both_flip \
    link_rev sub_flip link_rev_time sub_flip_time --out weights/
python inference.py --weights weights/                              # prediction CSV
```

Config keys for the methods above:
- `data.norm`, `data.links`, `data.bins_per_link`;
- `train.link_consistency`, `train.epoch_tta`, `train.stop_epoch`;
- `model.backbone_lr_mult`, `model.head_init`;
- `augment.xpmix_p` / `augment.xpmix_alpha` (cross-user blend);
- `experiment.seed` / `experiment.init_seed`.
