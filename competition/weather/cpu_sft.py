"""Run the registered dense, single-CPU recipe with Halo's pretrained loader and SFT trainer.

The stock single-rank launcher supplies a CUDA device number for a pretrained text model.
The CPU path calls the same whole-model loader with explicit CPU placement.
"""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.whole_model import load_whole_model
from scripts.training import sft


def main():
    args, config, model_args, dist = sft.parse_script_args(
        sft.SFTScriptArguments, sft.SFTConfig, sft.ModelArguments, sft.ParallelismArguments
    )
    if not config.use_cpu or config.packing or model_args.use_peft or torch.cuda.is_available():
        raise ValueError("This entry point only accepts the registered single-CPU full SFT recipe")
    ctx = sft.init_training_script(
        args, config, model_args, dist, script_prefix="sft", trainer_cls=sft.DistributedSFTTrainer
    )
    pc = ctx.parallelism_config
    (splits, prepared), presharded = sft.load_script_datasets(
        args, pc, loader=sft.load_datasets_auto, conversation_field=args.conversation_field
    )
    if not prepared:
        raise ValueError("Expected a native Halo-prepared weather corpus")
    location = model_args.model_name_or_path
    source = ModelSource(location, model_args.model_revision, location)
    hf_config = AutoConfig.from_pretrained(location, local_files_only=True)
    model = load_whole_model(
        AutoModelForCausalLM,
        source,
        pc,
        load_phase="TinyQwen pretrained CPU load",
        ep_config=None,
        place_on_device=False,
        config=hf_config,
        dtype=sft.resolve_training_dtype(config),
        attn_implementation="sdpa",
        device_map="cpu",
        trust_remote_code=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
    tokenizer = sft.apply_max_length(config, args, model, tokenizer)
    sft.apply_text_path_padding_side(tokenizer, False)
    metadata = sft.load_preprocessed_metadata(args.dataset)
    train, evaluation, _, collator = sft._prepare_text_data(
        splits, metadata, args, config, model_args, tokenizer, tokenizer, pc, model.config, model.generation_config
    )
    callbacks = sft.configure_balancing_and_build_callbacks(args, config, model, ctx)
    sft.disable_trl_dataset_prep(config)
    trainer = sft.DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=evaluation,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
        **sft.distributed_trainer_kwargs(args, pc, dataset_presharded=presharded),
    )
    sft.run_trainer(trainer, ctx, method_name="SFT", extra_start_log=["TinyQwen full SFT on CPU"])


if __name__ == "__main__":
    sft.with_distributed_teardown(main)()
