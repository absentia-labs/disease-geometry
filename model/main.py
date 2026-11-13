"""
train BERT-style masked language model
"""
import os, pickle
import numpy as np, pandas as pd, scanpy as sc

import wandb, accelerate, transformers

from disease_geometry.model.config import parse_args, set_seed
from disease_geometry.model.architecture.model import Polygene
from disease_geometry.model.architecture.curvature import Curvature
from disease_geometry.model.architecture.curvature_uncertainty import CurvatureUncertainty
from disease_geometry.model.train_utils.sharded_trainer import ShardedTrainer, UnitSphereConstraint
from disease_geometry.model.train_utils import GeneTokenizer, DataCollator, IterableAnnDataset

import wandb_workspaces.workspaces as workspaces
import wandb_workspaces.reports.v2 as reports

if __name__ == "__main__":
    config = parse_args()
    set_seed(config.seed)
    distributed_state = accelerate.PartialState()

    tokenizer = GeneTokenizer(config)
    np.random.shuffle(config.train_data_path)
    
    os.environ.update({ "WANDB_PROJECT": "Curvature", "WANDB_LOG_MODEL": "false",})
    print(config.output_dir)

    os.makedirs(config.output_dir, exist_ok=True) 
    with open(os.path.join(config.output_dir, "tokenizer.pkl"), "wb") as f: pickle.dump(tokenizer, f)

    # Load the configuration for a model
    model_config = transformers.AutoConfig.from_pretrained(config.model_config)
    model_config.n_layers, model_config.dim, model_config.n_heads, model_config.hidden_dim = config.n_layers, config.dim, 6, 2*config.dim
    model_config.head_hidden_layers = config.head_hidden_layers
    model_config.head_dropout, model_config.uncertainty_weight, model_config.perturbation_angle, model_config.temperature_range = config.head_dropout, config.uncertainty_weight, config.perturbation_angle, config.temperature_range
    model_kwargs = {"attn_implementation": "flash_attention_2"} if config.use_flash_attn else dict()
    model_kwargs['tokenizer'] = tokenizer
    model = {"polygene": Polygene, "curvature": Curvature, "curvature_uncertainty": CurvatureUncertainty}[config.architecture]._from_config(model_config, **model_kwargs)

    print("model (layers, dim, heads, hidden_dim):", (model_config.n_layers, model_config.dim, model_config.n_heads, model_config.hidden_dim))
    print("num params:", f"{sum(parameter.numel() for name, parameter in model.named_parameters()) / 1_000_000:.2f}M")

    data_collator = DataCollator(tokenizer=tokenizer)
    train_dataset = IterableAnnDataset(np.random.permutation(config.train_data_path).tolist(), config, tokenizer)
    eval_dataset = IterableAnnDataset(config.eval_data_path, config, tokenizer)

    training_args = transformers.TrainingArguments(
        output_dir=config.output_dir,
        overwrite_output_dir=True,
        logging_steps=400,
        logging_dir=config.output_dir,
        logging_first_step=True,

        save_total_limit=config.max_num_checkpoints,
        save_strategy="steps",
        save_steps=config.checkpoint_steps,
        run_name=config.output_dir.split('/')[-1],
        report_to=["wandb"],

        # training stability parameters
        warmup_steps=config.warmup_steps,
        learning_rate=config.learning_rate,
        max_grad_norm=1,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr": 0.1*config.learning_rate}, 
        weight_decay=config.weight_decay,

        num_train_epochs=config.epochs,

        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        dataloader_num_workers=config.dataloader_num_workers,
        accelerator_config={"dispatch_batches": False},
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        eval_delay=0,
        include_inputs_for_metrics=True,
    )

    eval_chunk = sc.read_h5ad(config.eval_data_path[0])
    trainer = ShardedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        test_type = eval_chunk.obs['test_type'].tolist() if 'test_type' in eval_chunk.obs.columns else None,
        callbacks=[UnitSphereConstraint()] if config.unit_sphere_constraint and config.architecture == "polygene" else None
    )

    #workspaces.Workspace(name="training", entity="lleger-ep", project="Curvature",
    #    sections=[workspaces.Section(name="General",
    #                                    panels=[
    #                                        reports.LinePlot( x="train/global_step", y=["train/loss", "eval/loss"]),
    #                                        reports.LinePlot( x="train/global_step", y=["train/learning_rate"]),
    #                                        reports.LinePlot( x="train/global_step", y=["train/grad_norm"])
    #                                    ],),
    #            workspaces.Section(name="Eval",
    #                                    panels=[
    #                                        reports.LinePlot( x="train/global_step", y=["train/loss", "eval/loss"]),
    #                                        reports.LinePlot( x="train/global_step", y=["train/learning_rate"]),
    #                                        reports.LinePlot( x="train/global_step", y=["train/grad_norm"])
    #                                    ],),
    #            ], ).save()

    trainer.train()
    trainer._save_checkpoint(trainer.model, trial=None)

    trainer.evaluate()

    wandb.finish()
