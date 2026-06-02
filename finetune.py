import os
import json
import random
import math
import time
import argparse
import torch
import deepspeed

from dypam_utils import (
    print_trainable_params, estimate_remaining_time, save_full_model,
    save_args, print_throughput_simple, convert_model,
    i_prompt, extract_answer, extract_answer_number, extract_answer_letter, clean_cache
)
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from deepspeed import get_accelerator
from deepspeed.monitor.monitor import MonitorMaster
from deepspeed.runtime.config import DeepSpeedConfig
from tqdm import tqdm

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from transformers import AutoModelForCausalLM, SchedulerType, get_scheduler

from utils.utils import (
    print_rank_0,
    to_device,
    set_random_seed,
    get_all_reduce_mean,
    int_or_float,
)

from utils.ds_utils import get_train_ds_config

from utils.model_utils import (
    load_hf_tokenizer,
    create_hf_model,
    get_optimizer_grouped_parameters,
    print_throughput
)

from utils.data_utils import SupervisedDataset, DataCollatorForSupervisedDataset


def parse_args():
    parser = argparse.ArgumentParser(description="DyPAM Training")
    parser.add_argument(
        "--data_path",
        nargs="*",
        default=["./data/train/commonsense_15k.json"],
        help="Path to the training dataset.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=16,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=2048,
        help="The maximum sequence length.",
    )
    parser.add_argument(
        "--val_set_size",
        type=int,
        default=0,
        help="Size of the validation set. If 0, no validation set is used.",
    )
    parser.add_argument(
        "--eval_step",
        type=int,
        default=800,
        help="Evaluation interval in steps.",
    )
    parser.add_argument(
        "--eval_delay",
        type=int_or_float,
        default=0,
        help="Delay before starting evaluation.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Initial learning rate (after warmup).",
    )
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="Weight decay to use."
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=1,
        help="Total number of training epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of update steps to accumulate before backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="cosine",
        help="The scheduler type to use.",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        ],
    )
    parser.add_argument("--num_warmup_ratio",
                        type=float,
                        help="Warmup ratio.")
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["fp16", "bf16", "fp32"],
        help="Training data type",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="Where to store the model."
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="local_rank for distributed training on gpus",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable HF gradient checkpointing for model.",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.0, help="Dropout rate."
    )
    # DeepSpeed
    parser.add_argument(
        "--offload", action="store_true", help="Enable ZeRO Offload techniques."
    )
    parser.add_argument(
        "--zero_stage",
        type=int,
        default=0,
        help="ZeRO optimization stage.",
    )

    # DyPAM
    parser.add_argument(
        "--dypam", action="store_true", help="Use DyPAM for parameter-efficient fine-tuning."
    )
    parser.add_argument(
        "--embed_dim", type=int, default=32, help="Dimension for token-frequency interaction."
    )
    parser.add_argument("--lora_dim", type=int, default=0, help="LoRA rank for token_proj.")
    parser.add_argument(
        "--gate_alpha", type=float, default=1.0,
        help="Alpha for gate modulation: scale = 1 + alpha * modulation."
    )
    parser.add_argument(
        "--freq_embed_init_std", type=float, default=0.01,
        help="Std for freq_embed initialization (0 for zeros)."
    )
    parser.add_argument(
        "--layer_bias_init_std", type=float, default=0.01,
        help="Std for layer_bias initialization (0 for zeros). Non-zero breaks symmetry."
    )
    parser.add_argument(
        "--head_wise_bias", action="store_true", default=False,
        help="Use per-head layer_bias instead of shared bias."
    )
    parser.add_argument(
        "--separate_qk_bias", action="store_true", default=True,
        help="Use separate layer_bias for Q and K."
    )
    parser.add_argument(
        "--no_separate_qk_bias", action="store_false", dest="separate_qk_bias",
        help="Share layer_bias between Q and K."
    )
    # Ablation flags
    parser.add_argument(
        "--no_token_wise", action="store_true", default=False,
        help="Ablation: disable token-wise modulation."
    )
    parser.add_argument(
        "--no_layer_wise", action="store_true", default=False,
        help="Ablation: disable layer-wise bias."
    )

    # Tensorboard logging
    parser.add_argument(
        "--enable_tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable tensorboard logging (default: True)"
    )
    parser.add_argument("--tensorboard_path", type=str, default="tensorboard")
    parser.add_argument(
        "--instruction_type", type=str, choices=["single", "multi"], default="single"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=500,
        help="Save deepspeed engine checkpoint interval.",
    )
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    # Init distributed training with DeepSpeed
    if args.local_rank == -1:
        device = torch.device(get_accelerator().device_name())
    else:
        get_accelerator().set_device(args.local_rank)
        device = torch.device(get_accelerator().device_name(), args.local_rank)
        deepspeed.init_distributed()

    args.global_rank = torch.distributed.get_rank()
    ds_config = get_train_ds_config(
        offload=args.offload,
        dtype=args.dtype,
        stage=args.zero_stage,
        enable_tensorboard=args.enable_tensorboard,
        tb_path=args.output_dir,
        tb_name="Training",
        profiler_path=args.output_dir,
    )

    ds_config["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
    ds_config["train_batch_size"] = (
        args.per_device_train_batch_size
        * torch.distributed.get_world_size()
        * args.gradient_accumulation_steps
    )

    set_random_seed(args.seed)
    torch.distributed.barrier()

    # Load tokenizer
    tokenizer = load_hf_tokenizer(
        args.model_name_or_path, fast_tokenizer=True
    )
    tokenizer.model_max_length = args.max_seq_len
    print_rank_0(f"Tokenizer: {tokenizer.model_max_length}", args.global_rank)

    # Load data
    set_random_seed(42)
    if 'common' in args.data_path[0]:
        args.data_type = 'common'
    elif 'math' in args.data_path[0]:
        args.data_type = 'math'
    else:
        raise NotImplementedError()

    if len(args.data_path) == 1 and ".json" in args.data_path[0]:
        print_rank_0(f"------json Data: {args.data_path[0]}", args.global_rank)
        train_dataset = SupervisedDataset(
            data_path=args.data_path[0],
            tokenizer=tokenizer,
            instruction_type=args.instruction_type,
            args=args,
        )
        if args.val_set_size > 0:
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset,
                [len(train_dataset) - args.val_set_size, args.val_set_size],
            )
            print_rank_0(
                f"Train set size: {len(train_dataset)}, Val set size: {len(val_dataset)}",
                args.global_rank,
            )

        data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    else:
        raise ValueError(
            "Only json format is supported. Please check your data format."
        )

    if args.local_rank == -1:
        train_sampler = RandomSampler(train_dataset)
        if args.val_set_size > 0:
            val_sampler = SequentialSampler(val_dataset)
    else:
        train_sampler = DistributedSampler(train_dataset)
        if args.val_set_size > 0:
            val_sampler = DistributedSampler(val_dataset)

    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.per_device_train_batch_size,
        collate_fn=data_collator,
    )
    if args.val_set_size > 0:
        val_dataloader = DataLoader(
            val_dataset,
            sampler=val_sampler,
            batch_size=args.per_device_eval_batch_size,
            collate_fn=data_collator,
        )

    args.total_step = len(train_dataloader)
    print_rank_0(f"Loading model from {args.model_name_or_path}", args.global_rank)

    # Load model
    model = create_hf_model(
        AutoModelForCausalLM,
        args.model_name_or_path,
        tokenizer,
        dropout=args.dropout,
    )

    model = convert_model(model, args)

    optimizer_grouped_parameters = get_optimizer_grouped_parameters(
        model, args.weight_decay, args.learning_rate
    )

    # Init DeepSpeed optimizer
    print('offload: ', args.offload)
    AdamOptimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
    optimizer = AdamOptimizer(
        optimizer_grouped_parameters, lr=args.learning_rate, betas=(0.9, 0.95)
    )

    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    num_warmup_steps = int(args.num_warmup_ratio * num_update_steps_per_epoch)
    print('WARMUP_STEP: ', num_warmup_steps, 'RATIO: ', args.num_warmup_ratio)
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=args.num_train_epochs * num_update_steps_per_epoch,
    )
    num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_num = sum(p.numel() for p in model.parameters())
    print(f"Number of trainable parameters: {num}, all: {all_num}, ratio:{num/all_num}")
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
        lr_scheduler=lr_scheduler,
        dist_init_required=True,
    )
    ds_self_config = DeepSpeedConfig(ds_config)
    monitor = MonitorMaster(ds_self_config.monitor_config)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Evaluation function
    @torch.no_grad()
    def evaluation(model, eval_dataloader):
        clean_cache()
        model.eval()
        losses = 0
        for step, batch in enumerate(eval_dataloader):
            batch = to_device(batch, device)
            with torch.no_grad():
                outputs = model(**batch)
            loss = outputs.loss
            losses += loss.float()
        losses = losses / (step + 1)
        try:
            losses = get_all_reduce_mean(losses)
        except:
            pass
        try:
            perplexity = torch.exp(losses).item()
        except OverflowError:
            perplexity = float("inf")
        model.train()
        return perplexity, losses.item()

    @torch.no_grad()
    def do_test(t_test_data, model, data_type, dataset):
        clean_cache()
        prompts = [i_prompt.format_map(example) for example in t_test_data]

        generations = []
        model.eval()
        batch_size = args.per_device_eval_batch_size
        set_random_seed(args.seed)
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"

        for i in tqdm(range(0, len(prompts), batch_size)):
            batch_prompts = prompts[i:i+batch_size]
            tokenized_prompts = tokenizer(
                    batch_prompts,
                    padding='longest',
                    return_tensors="pt"
                ).to(device)

            if hasattr(model, "module"):
                mconfig = model.module.config
            else:
                mconfig = model.config
            batch_outputs = model.generate(
                **tokenized_prompts,
                max_new_tokens=256,
                pad_token_id=mconfig.pad_token_id,
                eos_token_id=mconfig.eos_token_id,
                bos_token_id=mconfig.bos_token_id,
                do_sample=False,
            )
            prompt_len = tokenized_prompts.input_ids.shape[1]
            generated_ids = batch_outputs[:, prompt_len:]
            batch_generations = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            generations += batch_generations

        correct = 0
        miss = 0.001
        if data_type == 'common':
            for example, output in zip(t_test_data, generations):
                example['raw_output'] = output
                target = example["answer"].lower()
                predict = extract_answer(dataset, output)
                if target == predict:
                    correct += 1
                example['prediction'] = predict
        elif data_type == 'math':
            for example, output in zip(t_test_data, generations):
                example['raw_output'] = output
                target = example["answer"]
                if dataset.lower() in ['aqua']:
                    predict = extract_answer_letter(dataset, output)
                    if target == predict:
                        correct += 1
                else:
                    predict = extract_answer_number(dataset, output)
                    if abs(float(target) - predict) <= miss:
                        correct += 1
                example['prediction'] = predict
        tokenizer.padding_side = original_padding_side
        return correct

    def testing_all(model, data_sample=100, reverse=False, monitor=None, do_random=False, add_step=0, label='Test'):
        acc = []
        if args.data_type == 'common':
            all_ds = ['boolq', 'piqa', 'social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa', 'hellaswag', 'winogrande']
        elif args.data_type == 'math':
            all_ds = ['MultiArith', 'gsm8k', 'AddSub', 'AQuA', 'SingleEq', 'SVAMP', 'mawps']

        for dataset in all_ds:
            tpath = f'./data/test/{dataset}/test.json'
            t_test_data = json.load(open(tpath, 'r'))
            if do_random:
                set_random_seed(model.global_samples)
                t_test_data = random.sample(t_test_data, data_sample)
            else:
                if reverse:
                    t_test_data = t_test_data[-data_sample:]
                else:
                    t_test_data = t_test_data[:data_sample]
            correct = do_test(t_test_data, model, args.data_type, dataset)
            corr = correct/data_sample
            print(dataset, correct, f'/{data_sample}', f"{corr:.4f}")
            if monitor:
                events = [(f"{label}/{dataset}_corr", corr, model.global_samples+add_step)]
                monitor.write_events(events)
            acc.append(corr)
        corr = sum(acc) / len(acc)
        print('avg', f"{corr:.4f}")
        if monitor:
            events = [(f"{label}/avg_corr", corr, model.global_samples+add_step)]
            monitor.write_events(events)
        model.train()
        return

    if args.global_rank == 0:
        print_rank_0("Pickling the args ...", args.global_rank)
        save_args(args)

    print_rank_0("***** Running training *****", args.global_rank)
    args_dict = vars(args)
    formatted_args = json.dumps(args_dict, indent=4, sort_keys=True)
    print_rank_0(formatted_args, args.global_rank)

    print_trainable_params(model, args.global_rank, monitor)

    total_training_steps = args.num_train_epochs * num_update_steps_per_epoch
    all_steps = len(train_dataloader)
    print('total_training_steps: ', total_training_steps, 'all_steps', all_steps)
    best_val_loss = float("inf")
    final_saved_model_index = 0

    args.eval_step = args.eval_step * args.gradient_accumulation_steps

    for epoch in range(args.num_train_epochs):
        print_rank_0(
            f"Beginning of Epoch {epoch+1}/{args.num_train_epochs}, Total Micro Batches {len(train_dataloader)}",
            args.global_rank,
        )
        model.train()
        mean_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            model.zero_grad()
            start_time = time.time()
            batch = to_device(batch, device)
            outputs = model(**batch, use_cache=False)
            loss = outputs.loss
            model.backward(loss)
            model.step()

            end_time = time.time()
            if torch.distributed.get_rank() == 0 and step % 100 == 0:
                print_throughput(model, args, end_time - start_time,
                            args.global_rank,
                            estimate_remaining_time(all_steps, step, start_time, end_time))
            mean_loss += loss.item()
            events = [("Train/Samples/train_loss_2", loss, model.global_samples)]
            monitor.write_events(events)
            if step % 30 == 0:
                print(
                    f"Epoch: {epoch}, Step: {step}/{all_steps}, LR:{args.learning_rate}, loss = {loss:.4f}, Mean Loss: {mean_loss/(step+1):.4f}"
                )

        print_rank_0(
            f"Epoch {epoch+1}/{args.num_train_epochs} Train loss: {mean_loss/len(train_dataloader)}",
            args.global_rank,
        )
        ppl, val_loss = evaluation(model, val_dataloader)
        print_rank_0(
                    f"Validation perplexity: {ppl}, Validation loss: {val_loss}",
                    args.global_rank,
                )
        if not math.isinf(best_val_loss):
            print_rank_0(f"Best validation loss: {best_val_loss} at step: {final_saved_model_index}", args.global_rank)
        events = [("Train/Samples/val_loss", val_loss, model.global_samples)]
        monitor.write_events(events)
        model.tput_timer.update_epoch_count()
        if args.output_dir is not None:
            save_full_model(model, tokenizer, args.global_rank, args.output_dir, f"Epoch_{epoch}")


if __name__ == "__main__":
    main()
