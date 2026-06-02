"""
Unified evaluation script for DyPAM models.

Examples:
  # Evaluate single dataset
  python eval.py --data_path ./data/test --data_type math --dataset gsm8k --saved_path /path/to/model --output_dir ./results

  # Evaluate all datasets
  python eval.py --data_path ./data/test --data_type math --saved_path /path/to/model --output_dir ./results
"""

import os
import humanize
import datetime
import argparse
import time
import json
import torch
from torch.utils.data import DataLoader

from transformers import AutoModelForCausalLM
from accelerate import Accelerator
from accelerate.utils import gather_object
from tqdm import tqdm

from utils.utils import print_rank_0, set_random_seed
from utils.model_utils import load_hf_tokenizer, create_hf_model
from dypam_utils import (
    load_args, convert_model, i_prompt,
    calc_correct, re_calc_correct
)

# Dataset definitions
DATASETS = {
    'common': ['boolq', 'piqa', 'social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa', 'hellaswag', 'winogrande'],
    'math': ['MultiArith', 'gsm8k', 'AddSub', 'AQuA', 'SingleEq', 'SVAMP', 'mawps'],
}


def restore_model(saved_path, saved_args, epoch):
    """Load model and tokenizer from checkpoint."""
    if epoch != -1:
        model_path = os.path.join(saved_path, f'Epoch_{epoch}')
    else:
        model_path = saved_path
    print(f"Loading from: {model_path}")
    tokenizer = load_hf_tokenizer(model_path, fast_tokenizer=True)
    tokenizer.padding_side = "left"

    model = create_hf_model(
        AutoModelForCausalLM,
        model_path,
        tokenizer,
    )
    if epoch != -1:
        model = convert_model(model, saved_args, is_train=False)
        state_dict = torch.load(os.path.join(model_path, 'pytorch_model.bin'), map_location='cpu')
        model.load_state_dict(state_dict, strict=True)
    return model, tokenizer


def evaluate_single_dataset(args, model, tokenizer, accelerator, device, dataset):
    """Evaluate on a single dataset, returns (correct_count, total_count, save_outputs)."""
    tpath = f'{args.data_path}/{dataset}/test.json'
    t_test_data = json.load(open(tpath, 'r'))
    prompts = [i_prompt.format_map(example) for example in t_test_data]
    save_log_path = os.path.join(args.output_dir, f"{dataset}_predictions.jsonl")

    # Check if already computed (for batch mode with --all)
    if args.all and os.path.exists(save_log_path):
        print_rank_0(f"Skipping {dataset} (already computed)")
        all_data = []
        with open(save_log_path, "r") as f:
            for line in f:
                all_data.append(json.loads(line))
        correct = re_calc_correct(t_test_data, all_data, dataset, args.data_type)
        return correct, len(t_test_data), None

    # Run inference with DataLoader for balanced multi-GPU distribution
    indexed_prompts = list(enumerate(prompts))  # [(idx, prompt), ...]
    dataloader = DataLoader(
        indexed_prompts,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
    )
    dataloader = accelerator.prepare(dataloader)

    model_outputs = []
    if hasattr(model, "module"):
        mconfig = model.module.config
    else:
        mconfig = model.config

    for batch in tqdm(dataloader, disable=not accelerator.is_main_process, desc=dataset):
        idxs, batch_prompts = batch
        idxs = idxs.tolist()
        batch_prompts = list(batch_prompts)

        tokenized = tokenizer(
            batch_prompts,
            padding='longest',
            return_tensors="pt"
        ).to(device)

        batch_outputs = model.generate(
            **tokenized,
            max_new_tokens=256,
            pad_token_id=mconfig.pad_token_id,
            eos_token_id=mconfig.eos_token_id,
            bos_token_id=mconfig.bos_token_id,
            do_sample=False,
        )
        prompt_len = tokenized.input_ids.shape[1]
        generated_ids = batch_outputs[:, prompt_len:]
        batch_generations = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        for idx, gen in zip(idxs, batch_generations):
            model_outputs.append((idx, gen))

    # Gather from all GPUs and restore order
    all_outputs = gather_object(model_outputs)
    output_dict = dict(all_outputs)  # dedup by idx
    outputs = [output_dict[i] for i in range(len(prompts))]

    if not args.all:
        print(outputs[0])

    save_outputs, correct = calc_correct(t_test_data, outputs, dataset, args.data_type)
    print_rank_0(f"Saving outputs to {args.output_dir} with {dataset}")

    weighted_acc = correct / len(t_test_data)
    print_rank_0("Result {:.1f}, total: {}".format(weighted_acc * 100, len(t_test_data)))

    # Save predictions
    if accelerator.is_main_process:
        with open(save_log_path, "w") as fout:
            for example in save_outputs:
                fout.write(json.dumps(example) + "\n")

    return correct, len(t_test_data), save_outputs


def print_summary(all_res, args, start_time):
    """Print and save summary statistics."""
    total_corr = sum(v['corr'] for v in all_res.values())
    total_num = sum(v['num'] for v in all_res.values())
    micro_avg = total_corr / total_num

    macro_avg = sum(v['corr']/v['num'] for v in all_res.values()) / len(all_res)

    print(args.saved_path, 'Epoch:', args.epoch)
    print(all_res)
    print(f"micro: {micro_avg:.4f}, macro: {macro_avg:.4f}")
    end_time = time.time()
    seconds = end_time - start_time
    readable = humanize.precisedelta(datetime.timedelta(seconds=seconds))
    print(f"Elapsed: {readable}")

    # Save log
    log_data = {
        "results": all_res,
        "micro_avg": round(micro_avg, 4),
        "macro_avg": round(macro_avg, 4),
        "elapsed_time": readable,
    }
    log_path = os.path.join(args.output_dir, "all_res.log")
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=4)


@torch.no_grad()
def main(args):
    start_time = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine which datasets to evaluate
    args.all = False
    if args.dataset:
        datasets = [args.dataset]
    else:
        args.all = True
        datasets = DATASETS.get(args.data_type, [])

    if not datasets:
        print(f"Error: No datasets found for data_type '{args.data_type}'")
        return

    # Normal evaluation mode (requires GPU)
    accelerator = Accelerator()
    set_random_seed(args.seed)
    saved_args = load_args(args.saved_path)

    print_rank_0("Loading model and tokenizer...")
    model, tokenizer = restore_model(args.saved_path, saved_args, args.epoch)

    args.dtype = torch.float16 if args.dtype == 'fp16' else torch.float32 if args.dtype == 'fp32' else torch.bfloat16
    model = model.to(dtype=args.dtype, device=accelerator.device)
    model.eval()

    accelerator.wait_for_everyone()
    device = accelerator.device

    all_res = {}
    for dataset in datasets:
        print('dataset:', dataset)
        correct, total, _ = evaluate_single_dataset(args, model, tokenizer, accelerator, device, dataset)
        all_res[dataset] = {'corr': correct, 'num': total}

    # Print summary for batch mode
    if args.all:
        print_summary(all_res, args, start_time)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified evaluation script for DyPAM models")
    parser.add_argument("--data_path", type=str, required=True, help="Path to test data directory")
    parser.add_argument("--data_type", type=str, required=True, choices=['common', 'math'], help="Dataset type")
    parser.add_argument("--dataset", type=str, default="", help="Single dataset name (if not specified, evaluate all)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for predictions")
    parser.add_argument("--saved_path", type=str, required=True, help="Path to saved model checkpoint")
    parser.add_argument("--epoch", type=int, default=0, help="Epoch to load (-1 for base model)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed")
    parser.add_argument("--dtype", type=str, default='bf16', choices=['fp16', 'bf16', 'fp32'], help="Inference data type")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16, help="Batch size for evaluation")
    args = parser.parse_args()

    main(args)
