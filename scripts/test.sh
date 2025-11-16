export CUDA_VISIBLE_DEVICES=5 #,2,3,4,5,6,7
export PYTHONPATH=/workspace:$PYTHONPATH

python /model/tteng/GPC/DDBC/main.py \
  mode=rec_eval \
  loader.batch_size=32 \
  loader.eval_batch_size=1 \
  data=spotify \
  model=small \
  parameterization=subs \
  backbone=dit \
  model.length=77 \
  eval.checkpoint_path="/workspace/outputs/spotify/2025.11.16/142925/checkpoints/best.ckpt" \
  +wandb.offline=true

