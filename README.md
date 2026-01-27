# Flow++ (PyTorch)

PyTorch 2.10 / Python 3.13 rewrite of the Flow++ CIFAR-10 experiment from the paper:

> Flow++: Improving Flow-Based Generative Models with Variational Dequantization and Architecture Design

Only the CIFAR-10 setup is supported in this repo. Legacy TensorFlow code for other datasets may still exist in `flows_imagenet/`, `flows_celeba/`, and `flows/ablations/`, but it is not supported.

## Requirements

- Python 3.13
- PyTorch 2.10
- torchvision
- tensorboard

## Train (CIFAR-10)

```
python -m flowpp.run_cifar --logdir ./logs/cifar10
```

## Evaluate / Sample

```
python -m flowpp.run_cifar --eval_checkpoint ./logs/cifar10/checkpoints/model_XXXX.pt --save_samples ./samples.png
```

## Notes

- Data are loaded from torchvision and scaled to `[0, 255]` to match the original Flow++ preprocessing.
- Checkpoints store model + EMA weights.
