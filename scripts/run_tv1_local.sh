#!/usr/bin/env bash
# [Owner: TV1] Train + evaluate M1 R(2+1)D-18 and B0 MobileNetV3-GRU on a local GPU, then the M1 ablation.
# Reduced schedule: 8 epochs x 12000 balanced clips, patience 3 (results tagged r2plus1d_18 / mobilenet_gru).
# Effective batch 16 = 8 x grad_accum 2 so it fits a 4 GB GPU (RTX 2050).
#
#   bash scripts/run_tv1_local.sh            # main runs + ablation
#   STAGES=main bash scripts/run_tv1_local.sh
#   PY=python bash scripts/run_tv1_local.sh  # interpreter (default: .venv)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python.exe}
STAGES=${STAGES:-"main ablation"}
EPOCHS=8; SAMPLES=12000; PATIENCE=3
COMMON="--no_wandb --set train.batch_size=8 train.grad_accum=2 train.samples_per_epoch=$SAMPLES train.epochs=$EPOCHS train.patience=$PATIENCE"
export WANDB_MODE=disabled PYTHONIOENCODING=utf-8

run() { echo; echo "[$(date '+%F %T')] \$ $*"; "$@" </dev/null || echo "!!! failed ($?): $*"; }

full_model() {  # $1 = config name, $2 = model name
    local cfg=configs/$1.yaml ck=weights/$2_cls.pt
    echo; echo "==================== $1 ($2) ===================="
    [ -f "$ck" ] || run $PY -m src.train --config $cfg $COMMON
    [ -f "$ck" ] || { echo "!!! $1: no checkpoint, skipping"; return; }
    run $PY -m src.evaluate --config $cfg --ckpt $ck --mode cls --tag $2 --batch_size 16
    run $PY -m src.extract_features --config $cfg --ckpt $ck --batch_size 32
    run $PY -m src.train_mil --config $cfg
    for p in fp32 fp16; do run $PY -m src.benchmark --config $cfg --ckpt $ck --mode cls --precision $p --tag $2; done
}

ablation() {  # M1: input 112 vs 160, clip 16 vs 8 (shorter schedule, all three runs share it)
    # All 4 epochs always run (patience 4): with fewer, the dip at the learning-rate peak (epoch 2) stops a run
    # before it recovers and the ablation would compare warm-up checkpoints. Best epoch still chosen on val.
    local cfg=configs/m1_r2plus1d.yaml s="train.epochs=4 train.samples_per_epoch=6000 train.patience=4"
    echo; echo "==================== M1 ablation ===================="
    while read tag bs acc extra; do
        local ck=weights/${tag}_cls.pt
        [ -f "$ck" ] || run $PY -m src.train --config $cfg --no_wandb --tag $tag \
            --set train.batch_size=$bs train.grad_accum=$acc $s $extra
        [ -f "$ck" ] || continue
        run $PY -m src.evaluate --config $cfg --ckpt $ck --mode cls --tag $tag --batch_size 8 --set $extra
        run $PY -m src.benchmark --config $cfg --ckpt $ck --mode cls --precision fp32 --tag $tag --set $extra
    done <<EOF
r2plus1d_18_abl_s112_t16 8 2 data.input_size=112
r2plus1d_18_abl_s160_t16 4 4 data.input_size=160
r2plus1d_18_abl_s112_t8 16 1 data.clip_len=8 data.test_clip_stride=8
EOF
}

for st in $STAGES; do
    case $st in
        main) full_model m1_r2plus1d r2plus1d_18; full_model b0_mobilenet_gru mobilenet_gru ;;
        ablation) ablation ;;
    esac
done
echo; echo "[$(date '+%F %T')] TV1 pipeline finished"
