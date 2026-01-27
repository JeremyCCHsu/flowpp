CKPT=logs/cifar10-mgpu/checkpoints/model_7644.pt
python -m flowpp.synthesize \
  $CKPT \
  --device cpu

## batch size 32 takes 2.7 GB VRAM
CKPT=logs/cifar10-mgpu/checkpoints/model_7644.pt
python -m flowpp.fid_eval \
  $CKPT \
  --batch_size 32
