import os
import gc
import torch
import pickle
import re
from tqdm import tqdm
from utils.utils import print_rank_0


def print_throughput_simple(hf_model, args, e2e_time, rank=0, estimate_remaining_time=float('inf')):
    if rank <= 0:
        gpus_per_model = torch.distributed.get_world_size()
        seq_length = args.max_seq_len
        batch_size = args.per_device_train_batch_size
        samples_per_second = batch_size / e2e_time

        hf_model._num_params = sum([
            p.ds_numel if hasattr(p, "ds_tensor") else p.numel()
            for p in hf_model.parameters()
        ])
        params_in_billions = hf_model._num_params / (1e9)

        param_string = f"{params_in_billions:.3f} B" if params_in_billions != 0 else "NA"
        print(
            f"Model Parameters: {param_string}, Latency: {e2e_time:.2f}s, Samples/sec: {samples_per_second:.2f}, Time/seq {e2e_time/batch_size:.2f}s, Batch Size: {batch_size}, Sequence Length: {seq_length}, Remaining: {estimate_remaining_time//60}min"
        )


def print_trainable_params(model, rank, monitor=None):
    try:
        num = sum(p.numel() for p in model.module.parameters() if p.requires_grad)
        print([n for n, p in model.module.named_parameters() if p.requires_grad])
        all_num = sum(p.numel() for p in model.module.parameters())
        print_rank_0(f"Number of trainable parameters: {num}, all: {all_num}, ratio:{num/all_num}", rank)
        if monitor:
            events = [("Train/Samples/param_ratio", num/all_num, 0)]
            monitor.write_events(events)
    except Exception:
        pass


def estimate_remaining_time(all_steps, curr_steps, start_time, curr_time):
    if curr_steps == 0:
        return float('inf')
    elapsed_time = curr_time - start_time
    remaining_steps = all_steps - curr_steps
    remaining_time = remaining_steps * elapsed_time
    return remaining_time


def save_full_model(model_engine, tokenizer, global_rank, save_dir, tag):
    import deepspeed
    CONFIG_NAME = "config.json"
    WEIGHTS_NAME = "pytorch_model.bin"

    final_save = os.path.join(save_dir, tag)
    os.makedirs(final_save, exist_ok=True)

    model_engine.module.eval()

    with deepspeed.zero.GatheredParameters(model_engine.module.parameters(), modifier_rank=None):
        state_dict = model_engine.module.state_dict()

    output_model_file = os.path.join(final_save, WEIGHTS_NAME)
    output_config_file = os.path.join(final_save, CONFIG_NAME)

    if global_rank == 0:
        torch.save(state_dict, output_model_file)
        print('Save Full Model to', output_model_file)

        model_to_save = model_engine.module if hasattr(model_engine, 'module') else model_engine
        model_to_save.config.to_json_file(output_config_file)
        tokenizer.save_pretrained(final_save)


def dict_to_str(d: dict) -> str:
    return ", ".join(
        f"{k}: {v:.3g}" if isinstance(v, float) else f"{k}: {v}"
        for k, v in d.items()
    )


def save_args(args):
    os.makedirs(args.output_dir, exist_ok=True)
    file_path = os.path.join(args.output_dir, 'args.pkl')
    pickle.dump(args, open(file_path, 'wb'))


def load_args(save_path):
    file_path = os.path.join(save_path, 'args.pkl')
    return pickle.load(open(file_path, 'rb'))


def convert_model(model, args, is_train=True):
    from utils.model_utils import make_model_gradient_checkpointing_compatible
    if args.dypam:
        from dypam_models import convert_to_dypam_model, only_optimize_dypam_parameters
        print_rank_0("------use DyPAM------", args.global_rank)
        model = convert_to_dypam_model(model, args)
        if is_train:
            model = only_optimize_dypam_parameters(model, args)
            model = make_model_gradient_checkpointing_compatible(model)
    return model


i_prompt = '''<s> Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
'''


def extract_answer(dataset, sentence: str):
    sentence = sentence.lower()
    if dataset == 'boolq':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'true|false', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset == 'piqa':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'solution1|solution2', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset in ['social_i_qa', 'ARC-Challenge', 'ARC-Easy', 'openbookqa']:
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'answer1|answer2|answer3|answer4|answer5', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset == 'hellaswag':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'ending1|ending2|ending3|ending4', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]
    elif dataset == 'winogrande':
        sentence_ = sentence.strip()
        pred_answers = re.findall(r'option1|option2', sentence_)
        if not pred_answers:
            return ""
        return pred_answers[0]


def extract_answer_number(dataset, sentence: str) -> float:
    dataset = dataset.lower()
    if dataset in ["multiarith", "addsub", "singleeq", "gsm8k", "svamp", "mawps"]:
        sentence = sentence.replace(',', '')
        pred = [s for s in re.findall(r'-?\d+\.?\d*', sentence)]
        if not pred:
            return float('inf')
        pred_answer = float(pred[-1])
    else:
        raise NotImplementedError(' not support dataset: {}'.format(dataset))
    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError as e:
            pred_answer = float('inf')
    return pred_answer


def extract_answer_letter(dataset, sentence: str) -> str:
    sentence_ = sentence.strip()
    pred_answers = re.findall(r'A|B|C|D|E', sentence_)
    if pred_answers:
        if not pred_answers:
            return ''
        return pred_answers[0]
    else:
        return ''


def generate_test(model, tokenizer, device, prompts, batch_size, verbose=False):
    generations = []
    model.eval()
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
    if verbose:
        print(generations[0])
    return generations


def calc_correct(t_test_data, generations, dataset, data_type):
    save_outputs = []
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
            save_outputs.append(example)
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
            save_outputs.append(example)
    return save_outputs, correct


def clean_cache():
    gc.collect()
    torch.cuda.empty_cache()


def re_calc_correct(t_test_data, all_data, dataset, data_type):
    correct = 0
    miss = 0.001
    if data_type == 'common':
        for example in all_data:
            predict = example['prediction']
            target = example["answer"]
            if target == predict:
                correct += 1
    elif data_type == 'math':
        for example in all_data:
            predict = example['prediction']
            target = example["answer"]
            output = example['raw_output']
            if dataset.lower() in ['aqua']:
                predict = extract_answer_letter(dataset, output)
                if target == predict:
                    correct += 1
            else:
                predict = extract_answer_number(dataset, output)
                if abs(float(target) - predict) <= miss:
                    correct += 1
    return correct
