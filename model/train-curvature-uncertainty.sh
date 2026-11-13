#!/bin/bash
cd "$(dirname "$0")/../../"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate gene
export PYTHONPATH=$(pwd) CUDA_DEVICE_ORDER="PCI_BUS_ID" CUDA_VISIBLE_DEVICES=1
set -e

declare -A variants=(
    [curvature_sphere]=""
    [curvature_sphere_dropout]="--head_dropout 0.1"
    [curvature_sphere_dropout_uncertainty]="--head_dropout 0.1 --uncertainty_weight 0.1 --perturbation_angle 1.5707963 --temperature_range 0.05 20"
)

for name in curvature_sphere curvature_sphere_dropout curvature_sphere_dropout_uncertainty; do
    accelerate launch --mixed_precision=bf16 --num_processes=1 --num_machines 1 --dynamo_backend no \
    -m disease_geometry.model.main \
    --seed 3 \
    --output_dir "/home/lleger/Documents/weights/$name" \
    --vocab_path 'disease_geometry/model/vocab/' \
    --shard_size 10_000 \
    --train_data_path '/home/lleger/Documents/cxg/primary_train/cxg_chunk{00000..05516}.h5ad' \
    --eval_data_path '/home/lleger/Documents/cxg/primary_eval/mixed_cxg_eval.h5ad' \
    --gene_biotype '' \
    --included_phenotypes disease tissue cell_type sex development_stage assay \
    --num_top_genes 50_000 \
    --coarse_age \
    --max_sequence_length 2_000 \
    --architecture curvature_uncertainty \
    --model_config 'disease_geometry/model/architecture/curvature.json' \
    --dim 240 \
    --n_layers 6 \
    --head_hidden_layers 2 \
    --num_sampled_genes 500 \
    --num_reconstruction_genes 1_000 \
    --sparse \
    --epochs 0.08 \
    --batch_size 32 \
    --learning_rate 2e-4 \
    --weight_decay 5e-2 \
    --warmup_steps 2_000 \
    --eval_steps 100_000 \
    --checkpoint_steps 100_000 \
    --max_num_checkpoints 500 \
    --use_flash_attn \
    --dataloader_num_workers 16 \
    ${variants[$name]}

    python disease_geometry/analysis/embeddings/manifold_construction_curvature.py last "$name"
done

cd disease_geometry/nb
python igig_combined_report/run_cells.py uncertainty_regularization.ipynb "" 1,2,3,4,5
