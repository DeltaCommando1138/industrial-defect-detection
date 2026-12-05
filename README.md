# Industrial defect detection

This repository trains a ResNet50 and U-Net-style model on Real-IAD camera
images. The model predicts whether each camera view is defective and produces a
pixel-level defect mask.

## Prepare the data

Place the extracted dataset at `data/realiad_256`, then create reproducible,
object-disjoint CSV splits:

```bash
python3 src/prepare_realiad.py
```

## Train the single-view baseline

From the repository root, run:

```bash
python3 src/train.py \
  --category phone_battery \
  --epochs 20 \
  --frozen-epochs 1 \
  --batch-size 8 \
  --learning-rate 0.0001 \
  --select-by loss \
  --checkpoint checkpoints/phone_battery.pt
```

This is the exact configuration used to produce the reported checkpoint
(`no_aug.pt`): no augmentation, no hard-negative mining
(`--empty-top-k`/`--positive-dice-only` left at their defaults), and
checkpoint selection by lowest validation loss rather than Dice. With
`--frozen-epochs 1`, only the first epoch trains the new classification and
segmentation layers with the encoder frozen; from epoch 2 onward, `layer3`
and `layer4` are fine-tuned at a reduced learning rate.

## Evaluate image classification and segmentation

The evaluator chooses the mask threshold using validation Dice, then applies
that unchanged threshold to the test split:

```bash
python3 src/evaluate.py \
  --checkpoint checkpoints/phone_battery.pt \
  --category phone_battery \
  --batch-size 8
```

It reports validation and test Dice plus the per-camera classification confusion
matrix, accuracy, precision, recall, specificity, and F1.

## Evaluate the final product decision

Each product has five camera views. The product evaluator uses the highest of
the five classification probabilities, so one positive camera flags the entire
product:

```bash
python3 src/evaluate_product.py \
  --checkpoint checkpoints/phone_battery.pt \
  --category phone_battery \
  --batch-size 8 \
  --minimum-recall 0.95
```

Thresholds are selected only from validation products and then applied
unchanged to test products. The script also reports results at the fixed `0.5`
threshold.

For a quick one-batch check before a full run:

```bash
python3 src/train.py --epochs 1 --batch-size 1 --max-batches 1
```
