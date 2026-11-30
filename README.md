# Checking CNN saliency maps

Do explanation maps identify pixels that matter to a CNN's prediction?

[PDF presentation](presentation.pdf)

I compared gradient saliency and Integrated Gradients (IG) with random pixel removal on
MNIST. When 20% of each image's nonzero pixels were erased, accuracy was 74.4% for saliency,
63.3% for IG, and 97.7% for random removal. Clean accuracy on these 1,000 images was 98.4%.
IG found more damaging pixels in this test, although erasing pixels can create unnatural digits.

## Data and model

MNIST has 60,000 training and 10,000 test images, each 28 by 28 pixels. The saved CNN and
training script come from my [earlier MNIST project](https://github.com/zzho325/ai-hw-fall-2026-aa).
The training split was 55,000 training and 5,000 validation images, with seed 42. Training
used Adam at 0.001, batch size 256, and eight epochs, with rotations up to 10 degrees and
translations up to 8%. Epoch 7 had the best validation accuracy and was saved.
The CNN has 105,866 parameters and scores 9,860/10,000 (98.60%) on the full test set.

The new explanation experiment uses the first 100 test images of each digit in the original
dataset order, including mistakes: 1,000 images total. This keeps the digits balanced and
64-step IG practical on a CPU. Every method uses the same subset and fixed CNN.

## Approach and results

Saliency takes the absolute input gradient of the original predicted-class logit.
IG integrates that gradient from a black image to the input using 64 midpoint steps.
Both methods rank pixels by absolute attribution. I only remove nonzero pixels, setting
them to zero; each method removes the same rounded number from each image. Rankings and
target classes stay fixed as more pixels are removed. Random removal uses seed 42.

| Nonzero pixels removed | Saliency accuracy | IG accuracy | Random accuracy |
|---|---:|---:|---:|
| 0% | 98.4% | 98.4% | 98.4% |
| 20% | 74.4% | 63.3% | 97.7% |
| 50% | 31.0% | 22.6% | 87.8% |

I also compared maps before and after replacing all CNN weights with a fresh initialization
(seed 123), holding the target classes fixed. Mean Spearman rank correlation over nonzero
pixels was 0.039 for saliency and 0.454 for IG. Some IG ranking structure remains after the
reset. Multiplying by the input may contribute to that similarity. I would start with IG
for finding damaging pixels and check its maps against the weight-reset result.

## Run

Use Python 3.12, then run from this directory:

```sh
python -m pip install -r requirements.txt
python explain.py
```

This downloads MNIST and uses the included `checkpoints/cnn.pt`. It writes the full deletion
table, per-image randomization correlations, summary, and three figures to `results/`.
To train a new model instead, run `python train.py` first; this replaces the saved weights.
The submitted results use the included checkpoint.

Code: [explain.py](explain.py), [model.py](model.py), [train.py](train.py).

## Related methods

- Simonyan, Vedaldi and Zisserman, [Deep Inside Convolutional Networks](https://arxiv.org/abs/1312.6034), 2014. Input gradients for class saliency.
- Sundararajan, Taly and Yan, [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a.html), 2017. Integrated Gradients and its sensitivity and implementation-invariance requirements.
- Adebayo et al., [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292), 2018. Parameter randomization as a check on model dependence.
- Data loader and download sources: [Torchvision MNIST](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py).
