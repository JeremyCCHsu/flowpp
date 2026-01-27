## 32 GB VRAM can hold 48 32x32x3 images

# python \
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun  \
  --standalone \
  --nproc_per_node=8  \
  --master_port=12545 \
-m flowpp.run_cifar \
  --logdir ./logs/cifar10-mgpu \
  --batch_size 48 
