import argparse
import hashlib
import math
import os
import time
from argparse import ArgumentParser, Namespace
from typing import List, Optional, Tuple, Union, Dict

import torch
import torch.distributed as dist
import torch.nn as nn
from accelerate.utils import set_seed
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer

from datasets import load_dataset
from specforge import (
    AutoDraftModelConfig,
    AutoEagle3DraftModel,
    OnlineEagle3Model,
    QwenVLOnlineEagle3Model,
)
from specforge.args import SGLangBackendArgs, TrackerArgs
from specforge.data import (
    build_eagle3_dataset,
    build_offline_eagle3_dataset,
    generate_vocab_mapping_file,
    prepare_dp_dataloaders,
)
from specforge.distributed import (
    destroy_distributed,
    get_dp_group,
    get_draft_dp_group,
    get_draft_sp_group,
    get_tp_group,
    init_distributed,
)
from specforge.modeling.target import (
    SGLangEagle3TargetModel,
    Eagle3TargetModel,
    TargetHead,
    get_eagle3_target_model,
)
from specforge.optimizer import BF16Optimizer
from specforge.tracker import Tracker, create_tracker, get_tracker_class
from specforge.utils import (
    create_draft_config_from_target,
    get_last_checkpoint,
    print_args_with_dots,
    print_on_rank0,
    print_with_rank,
    rank_0_priority,
)


def parse_args() -> Tuple[ArgumentParser, Namespace]:
    """
    This function is used to parse the arguments for the training script.
    """
    parser = argparse.ArgumentParser(description="Train Eagle3 with online data")

    # add model-related arguments
    model_group = parser.add_argument_group("model")
    model_group.add_argument("--target-model-path", type=str, required=True)
    model_group.add_argument(
        "--trust-remote-code", action="store_true", help="Trust remote code"
    )
    model_group.add_argument(
        "--draft-model-config",
        type=str,
        required=False,
        help="Draft model config path. If not provided, will auto-generate from target model.",
    )
    model_group.add_argument(
        "--embedding-key",
        type=str,
        default="model.embed_tokens.weight",
        help="The key of the embedding weight to load from the target model",
    )
    model_group.add_argument(
        "--lm-head-key",
        type=str,
        default="lm_head.weight",
        help="The key of the lm head weight to load from the target model, this is only required for offline training",
    )
    model_group.add_argument(
        "--is-vlm", action="store_true", help="Whether the target model is a VLM"
    )
    model_group.add_argument(
        "--target-model-backend",
        type=str,
        default="sglang",
        choices=["sglang", "hf", "custom"],
        help="The backend of the target model",
    )

    # dataset arguments
    dataset_group = parser.add_argument_group("dataset")
    dataset_group.add_argument("--train-data-path", type=str, required=True)
    dataset_group.add_argument("--train-hidden-states-path", type=str, default=None)
    dataset_group.add_argument("--eval-hidden-states-path", type=str, default=None)
    dataset_group.add_argument("--eval-data-path", type=str, default=None)
    dataset_group.add_argument("--chat-template", type=str, default="llama3")
    dataset_group.add_argument(
        "--is-preformatted",
        action="store_true",
        help="Whether the input data is preformatted text with the chat template already applied to the conversation messages.",
    )
    dataset_group.add_argument(
        "--train-only-last-turn",
        action="store_true",
        help="If set, only the last assistant turn in each conversation contributes to the loss. "
        "Useful for thinking models where conversation history may lack thought processes.",
    )
    dataset_group.add_argument("--build-dataset-num-proc", type=int, default=8)
    dataset_group.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=4,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    # training hyper params
    training_group = parser.add_argument_group("training")
    training_group.add_argument("--num-epochs", type=int, default=10)
    training_group.add_argument(
        "--max-num-steps",
        type=int,
        default=None,
        help="The maximum number of steps to train. If not provided, will be calculated as num_epochs * steps_per_epoch",
    )
    training_group.add_argument("--batch-size", type=int, default=1)
    training_group.add_argument("--learning-rate", type=float, default=1e-4)
    training_group.add_argument("--max-length", type=int, default=2048)
    training_group.add_argument("--warmup-ratio", type=float, default=0.015)
    training_group.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="Total training steps. If not provided, will be calculated as num_epochs * steps_per_epoch",
    )
    training_group.add_argument("--max-grad-norm", type=float, default=0.5)
    training_group.add_argument(
        "--ttt-length",
        type=int,
        default=7,
        help="The length for Test-Time Training (TTT).",
    )
    training_group.add_argument(
        "--kv-cache-layer-id",
        type=int,
        default=None,
        help="Extract KV cache from the target model at this layer id during online training.",
    )
    training_group.add_argument("--resume", action="store_true")
    training_group.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="directory includes the checkpoint to start training with",
    )
    training_group.add_argument("--eval-interval", type=int, default=5000)
    training_group.add_argument("--save-interval", type=int, default=5000)
    training_group.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Log training metrics every N steps",
    )
    training_group.add_argument("--seed", type=int, default=0)
    training_group.add_argument("--draft-accumulation-steps", type=int, default=1)
    training_group.add_argument(
        "--use-dynamic-length-training",
        action="store_true",
        help="Use dynamic stopping mechanism training with <IDK> token",
    )
    training_group.add_argument(
        "--idk-token",
        type=str,
        default=None,
        help="Special token to indicate uncertainty (used in dynamic training)",
    )
    training_group.add_argument(
        "--use-main-model-lm-head",
        action="store_true",
        help="Whether to use the LM head from the main target model for draft model training.",
    )

    # data processing type
    optimization_group = parser.add_argument_group("optimization")
    optimization_group.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="The size of the tensor parallel for the target model",
    )
    # distributed training
    optimization_group.add_argument("--sp-ulysses-size", type=int, default=1)
    optimization_group.add_argument("--sp-ring-size", type=int, default=1)
    optimization_group.add_argument(
        "--attention-backend",
        type=str,
        default="flex_attention",
        help="The attention backend for the draft model",
    )

    # other args
    other_group = parser.add_argument_group("others")
    other_group.add_argument("--cache-key", type=str, default=None)
    other_group.add_argument("--cache-dir", type=str, default="./cache")
    other_group.add_argument("--output-dir", type=str, required=True)
    other_group.add_argument("--verbose", action="store_true")
    other_group.add_argument(
        "--dist-timeout",
        type=int,
        default=20,
        help="Timeout for collective communication in minutes",
    )
    other_group.add_argument(
        "--model-download-dir",
        type=str,
        default=None,
        help="The directory to download the target model to",
    )

    # vlm related args
    vlm_group = parser.add_argument_group("vlm")
    vlm_group.add_argument(
        "--min-pixels", type=int, default=50176
    )  # 64*28*28 for qwen2.5-vl
    vlm_group.add_argument(
        "--max-pixels", type=int, default=802816
    )  # 1024*28*28 for qwen2.5-vl

    # profiling related args
    profiling_group = parser.add_argument_group("profiling")
    profiling_group.add_argument("--profile", action="store_true")
    profiling_group.add_argument("--profile-start-step", type=int, default=30)
    profiling_group.add_argument("--profile-num-steps", type=int, default=4)
    profiling_group.add_argument("--profile-record-shapes", action="store_true")

    # sglang target model backend related args
    sglang_group = parser.add_argument_group("sglang target model backend")
    SGLangBackendArgs.add_args(sglang_group)

    # tracker related args
    tracker_group = parser.add_argument_group("tracker")
    TrackerArgs.add_args(tracker_group)

    args = parser.parse_args()
    return parser, args


def build_tracker(args: Namespace, parser: ArgumentParser) -> Tracker:
    """
    Build the experiment tracker according to the report_to argument.

    Args:
        args: The arguments for the training script.
        parser: The parser for the training script.

    Returns:
        The experiment tracker.
    """
    tracker_class = get_tracker_class(args.report_to)
    if tracker_class:
        tracker_class.validate_args(parser, args)
    else:
        parser.error(f"Unknown tracker: {args.report_to}")
    tracker = create_tracker(args, args.output_dir)
    return tracker


def build_target_model(
    args: Namespace, draft_model_config: AutoDraftModelConfig, is_online: bool = True
) -> Tuple[Union[Eagle3TargetModel, TargetHead], Optional[AutoProcessor]]:
    """
    Build the target model according to the arguments.

    Args:
        args: The arguments for the training script.
        draft_model_config: The draft model config.

    Returns:
        The target model.
    """
    if is_online:
        if (
            args.is_vlm
            and draft_model_config.target_model_type == "qwen2_5_vl"
            and args.tp_size == 1
        ):
            from transformers import Qwen2_5_VLForConditionalGeneration

            target_model = (
                Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    pretrained_model_name_or_path=args.target_model_path,
                    torch_dtype=torch.bfloat16,
                )
                .eval()
                .cuda()
            )
        else:
            if args.target_model_backend == "sglang":
                target_model_kwargs = SGLangBackendArgs.from_args(args).to_kwargs()
            else:
                target_model_kwargs = {}
            target_model = get_eagle3_target_model(
                pretrained_model_name_or_path=args.target_model_path,
                backend=args.target_model_backend,
                torch_dtype=torch.bfloat16,
                device="cuda",
                cache_dir=args.model_download_dir,
                **target_model_kwargs,
                trust_remote_code=args.trust_remote_code,
            )

        # set the aux hidden states layers
        # New MTP structure: only use the last decoder layer hidden states
        # This is different from EAGLE3 which uses 3 aux layers
        if (
            hasattr(draft_model_config, "eagle_config")
            and draft_model_config.eagle_config is not None
            and "eagle_aux_hidden_state_layer_ids" in draft_model_config.eagle_config
        ):
            # Use provided aux layer ids from config
            target_model.set_aux_hidden_states_layers(
                draft_model_config.eagle_config["eagle_aux_hidden_state_layer_ids"]
            )
        else:
            target_model.set_aux_hidden_states_layers()

        if hasattr(target_model, "set_kv_cache_layer_id"):
            target_model.set_kv_cache_layer_id(args.kv_cache_layer_id)

        if args.is_vlm:
            processor = AutoProcessor.from_pretrained(
                args.target_model_path,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
            )
        else:
            processor = None

        return target_model, processor
    else:
        target_head = TargetHead.from_pretrained(
            model_path=args.target_model_path,
            lm_head_key=args.lm_head_key,
            cache_dir=args.model_download_dir,
            trust_remote_code=args.trust_remote_code,
        )
        return target_head, None


def sanity_check(args: Namespace) -> None:
    """
    Perform sanity checks on the arguments.

    Args:
        args: The arguments for the training script.

    Returns:
        None
    """
    args.dp_size = dist.get_world_size() // args.tp_size
    args.target_batch_size = args.tp_size * args.batch_size
    args.draft_accumulation_steps = (
        args.draft_accumulation_steps * args.sp_ulysses_size * args.sp_ring_size
    )


def build_draft_model(args: Namespace) -> Tuple[AutoDraftModelConfig, nn.Module]:
    # Handle draft model config
    if args.draft_model_config is None:
        # Auto-generate and save config file
        auto_config_path = create_draft_config_from_target(
            target_model_path=args.target_model_path, cache_dir=args.model_download_dir
        )
        draft_model_config = AutoDraftModelConfig.from_file(auto_config_path)
    else:
        # Use provided config file
        draft_model_config = AutoDraftModelConfig.from_file(args.draft_model_config)

    # Handle base ckpt, config file
    draft_model_last_checkpoint = None
    if args.ckpt_dir is not None:
        if os.path.isdir(args.ckpt_dir):
            draft_model_config = AutoDraftModelConfig.from_file(
                os.path.join(args.ckpt_dir, "config.json")
            )
            draft_model_last_checkpoint = args.ckpt_dir
            print_on_rank0(f"Finetuning from base model: {draft_model_last_checkpoint}")
        else:
            raise ValueError(
                f"Provided base model dir {args.ckpt_dir} is not a valid directory."
            )

    # detecting last ckpt for draft model
    if args.resume and os.path.isdir(args.output_dir):
        print_on_rank0(args.output_dir)
        draft_model_last_checkpoint = get_last_checkpoint(args.output_dir)
        print_on_rank0(f"Last checkpoint detected: {draft_model_last_checkpoint}")

    if draft_model_last_checkpoint:
        draft_model = AutoEagle3DraftModel.from_pretrained(
            draft_model_last_checkpoint,
            attention_backend=args.attention_backend,
            torch_dtype=torch.bfloat16,
        ).cuda()
    else:
        draft_model = AutoEagle3DraftModel.from_config(
            draft_model_config,
            attention_backend=args.attention_backend,
            torch_dtype=torch.bfloat16,
        ).cuda()

    draft_model.load_embedding(args.target_model_path, embedding_key=args.embedding_key)
    draft_model.freeze_embedding()

    if args.use_main_model_lm_head:
        assert draft_model_config.draft_vocab_size == draft_model_config.vocab_size, \
            "When using the main model LM head, the draft vocab size must match the target vocab size."
        draft_model.load_lm_head(args.target_model_path, lm_head_key=args.lm_head_key)
        draft_model.freeze_lm_head()
        print_with_rank("Loaded and froze LM head from the main target model for draft model.")

    return draft_model_config, draft_model


def build_dataloaders(
    args: Namespace,
    draft_model_config: AutoDraftModelConfig,
    processor: Optional[AutoProcessor] = None,
) -> Tuple[DataLoader, str, Optional[DataLoader]]:
    # build dataloaders
    tokenizer = AutoTokenizer.from_pretrained(
        args.target_model_path, trust_remote_code=args.trust_remote_code
    )

    # convert to dataloader
    cache_params_string = (
        f"{args.train_data_path}-"
        f"{args.max_length}-"
        f"{args.chat_template}-"
        f"{args.target_model_path}"  # Tokenizer may also different
    )
    cache_key = hashlib.md5(cache_params_string.encode()).hexdigest()
    train_dataset = load_dataset("json", data_files=args.train_data_path)["train"]
    is_online = (
        args.train_data_path is not None and args.train_hidden_states_path is None
    )

    # if args.ttt_length != 1:
    #     print_with_rank(
    #         f"TTT is disabled; overriding ttt_length {args.ttt_length} -> 1"
    #     )
    #     args.ttt_length = 1
    with rank_0_priority():
        train_eagle3_dataset = build_eagle3_dataset(
            dataset=train_dataset,
            tokenizer=tokenizer,
            chat_template=args.chat_template,
            max_length=args.max_length,
            cache_dir=os.path.join(args.cache_dir, "processed_dataset"),
            cache_key=cache_key,
            is_vlm=args.is_vlm,
            is_preformatted=args.is_preformatted,
            processor=processor,
            num_proc=args.build_dataset_num_proc,
            train_only_last_turn=args.train_only_last_turn,
        )
        vocab_mapping_path = generate_vocab_mapping_file(
            dataset=train_eagle3_dataset,
            target_vocab_size=draft_model_config.vocab_size,
            draft_vocab_size=draft_model_config.draft_vocab_size,
            cache_dir=os.path.join(args.cache_dir, "vocab_mapping"),
            cache_key=cache_key,
        )

        if not is_online:
            train_eagle3_dataset = build_offline_eagle3_dataset(
                args.train_hidden_states_path,
                args.max_length,
            )

    train_dataloader = prepare_dp_dataloaders(
        train_eagle3_dataset,
        args.target_batch_size,
        num_workers=args.dataloader_num_workers,
        shuffle=True,
        process_group=(
            get_draft_dp_group()
            if args.attention_backend == "usp" and not is_online
            else get_dp_group()
        ),
        is_vlm=args.is_vlm,
    )

    if args.eval_data_path is not None or args.eval_hidden_states_path is not None:
        if args.eval_data_path is not None:
            eval_dataset = load_dataset("json", data_files=args.eval_data_path)["train"]
            eval_eagle3_dataset = build_eagle3_dataset(
                eval_dataset,
                tokenizer,
                args.chat_template,
                args.max_length,
                is_vlm=args.is_vlm,
                processor=processor,
                num_proc=args.build_dataset_num_proc,
                is_preformatted=args.is_preformatted,
                train_only_last_turn=args.train_only_last_turn,
            )
        elif args.eval_hidden_states_path is not None:
            eval_eagle3_dataset = build_offline_eagle3_dataset(
                args.eval_hidden_states_path,
                args.max_length,
            )
        eval_dataloader = prepare_dp_dataloaders(
            eval_eagle3_dataset,
            args.target_batch_size,
            num_workers=args.dataloader_num_workers,
            shuffle=False,
            process_group=(
                get_draft_dp_group()
                if args.attention_backend == "usp" and not is_online
                else get_dp_group()
            ),
            is_vlm=args.is_vlm,
        )
        print_with_rank("Initialized eval dataloader")
    else:
        eval_dataloader = None
    return (
        train_dataloader,
        vocab_mapping_path,
        eval_dataloader,
    )


def save_checkpoints(
    args: Namespace,
    epoch: int,
    step: int,
    eagle3_model: nn.Module,
    optimizer: Optimizer,
):
    epoch_output_dir = os.path.join(args.output_dir, f"epoch_{epoch}_step_{step}")
    if dist.get_rank() == 0:
        os.makedirs(epoch_output_dir, exist_ok=True)
    dist.barrier()

    with FSDP.state_dict_type(eagle3_model, StateDictType.FULL_STATE_DICT):
        model_state_dict = eagle3_model.state_dict()
        state_to_save = {
            "epoch": epoch,
            "global_step": step,
            "args": args,
        }
        state_to_save.update(optimizer.state_dict())
        draft_model_state_dict = {
            k.replace("draft_model.", ""): v
            for k, v in model_state_dict.items()
            if "draft_model." in k and "embed" not in k.lower()
        }

        if dist.get_rank() == 0:
            torch.save(
                state_to_save,
                os.path.join(epoch_output_dir, "training_state.pt"),
            )
            print_on_rank0(
                f"Saved full training state to {epoch_output_dir}/training_state.pt"
            )
            eagle3_model.draft_model.save_pretrained(
                epoch_output_dir,
                state_dict=draft_model_state_dict,
            )
            print_on_rank0(f"Saved model configuration to {epoch_output_dir}")
        dist.barrier()


def run_forward_dynamic_length(
    args: Namespace,
    eagle3_model: nn.Module,
    data: dict,
    target_model: Eagle3TargetModel,
    is_online: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], int]:
    """
    Dynamic-length forward:
    - Use target model to compute dynamic_length
    - Pass dynamic_length into eagle3_model via kwargs
    - Do NOT modify ground truth / loss mask
    """

    assert is_online, "run_forward_dynamic_length only supports online mode"

    input_ids = data["input_ids"].cuda()
    attention_mask = data["attention_mask"].cuda()
    loss_mask = data["loss_mask"].cuda()

    # print('run forward dynamic length:', input_ids.shape, attention_mask.shape, loss_mask.shape)

    # 1. Generate Eagle3 data (unchanged) with logits
    eagle3_data = target_model.generate_eagle3_data(
        input_ids=input_ids,
        attention_mask=attention_mask,
        loss_mask=loss_mask,
    )

    input_ids = get_dp_data_shard_from_tp(eagle3_data.input_ids)
    attention_mask = get_dp_data_shard_from_tp(eagle3_data.attention_mask)
    loss_mask = get_dp_data_shard_from_tp(eagle3_data.loss_mask)
    target = get_dp_data_shard_from_tp(eagle3_data.target)
    hidden_states = get_dp_data_shard_from_tp(eagle3_data.hidden_states)
    if eagle3_data.kv_cache is not None:
        # Get num_kv_heads from target model config
        if hasattr(target_model, "model") and hasattr(target_model.model, "config"):
            config = target_model.model.config
        elif hasattr(target_model, "config"):
            config = target_model.config
        else:
            raise ValueError("Could not find model config to get num_kv_heads")

        num_kv_heads = getattr(config, "num_key_value_heads", None)
        if num_kv_heads is None:
            # Fallback for models with different attribute names
            num_kv_heads = getattr(config, "num_kv_heads", None)
        if num_kv_heads is None:
            raise ValueError("Could not find num_key_value_heads in model config")

        cache_key, cache_value = get_kv_cache_from_tp(
            eagle3_data.kv_cache, num_kv_heads=num_kv_heads
        )
        past_key_values = (cache_key, cache_value)
    else:
        past_key_values = None

    B, T = input_ids.shape
    device = input_ids.device

    # 2. Compute top-1 predictions
    top1_ids = target.argmax(dim=-1)  # [B, T]
    # print(f"top1_ids: {top1_ids.shape}")

    # 3. Compute dynamic length per sample
    # 连续 top1 == GT 的 token 个数
    # Decode一下每一次的top1预测，同时也decode一下数据集的input_id，比较一下

    # tokenizer = AutoTokenizer.from_pretrained(args.target_model_path)
    # print("Sample top1 vs GT comparison:")
    # for i in range(min(2, B)):
    #     top1_decoded = tokenizer.decode(
    #         top1_ids[i, :].cpu().numpy(), skip_special_tokens=True
    #     )
    #     gt_decoded = tokenizer.decode(
    #         input_ids[i, :].cpu().numpy(), skip_special_tokens=True
    #     )
    #     print(f"Top1  : {top1_decoded}")
    #     print(f"GT    : {gt_decoded}")

    dyn_lengths = []

    # for b in range(B):
    #     per_pos_lengths = []
    #     for t in range(T):
    #         if loss_mask[b, t] == 0 or t >= T - 1:
    #             per_pos_lengths.append(0)
    #             continue
    #         cur_len = 0
    #         # k 表示预测 input_ids[k+1] 的位置
    #         for k in range(t, T - 1):
    #             # 当前预测位置不参与 loss
    #             if loss_mask[b, k] == 0:
    #                 break
    #             # 被预测的 next token 不参与 loss（可选但推荐）
    #             if loss_mask[b, k + 1] == 0:
    #                 break
    #             # top-1 是否命中下一个 token
    #             if top1_ids[b, k] == input_ids[b, k + 1]:
    #                 cur_len += 1
    #             else:
    #                 break
    #         per_pos_lengths.append(cur_len)
    #     dyn_lengths.append(per_pos_lengths)

    # Vectorized implementation
    top1_ids = top1_ids.view(B, T).to(device)       # 确保形状是 [B, T]

    # correctness mask: [B, T-1]
    correct = (
        (top1_ids[:, :-1] == input_ids[:, 1:]) &
        (loss_mask[:, :-1].view(B, T - 1).bool()) &
        (loss_mask[:, 1:].view(B, T - 1).bool())
    )

    dyn_lengths = torch.zeros((B, T), device=device, dtype=torch.long)
    dp = torch.zeros((B,), device=device, dtype=torch.long)
    for k in range(T - 2, -1, -1):
        dp = correct[:, k].long() * (dp + 1)
        dyn_lengths[:, k] = dp
        

    # mask out positions that do not participate in loss
    dyn_lengths = dyn_lengths * loss_mask.view(B, T).long()

    # 简单 batch 统计（仅看第一个样本）
    lens = dyn_lengths[0]
    print(
        f"Dynamic length stats (sample 0): "
        f"len={len(lens)}, "
        f"min={min(lens)}, "
        f"max={max(lens)}, "
        f"mean={sum(lens)/len(lens):.3f}"
    )

    # 4. Eagle forward with dynamic_length
    plosses, _, acces, training_details = eagle3_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        loss_mask=loss_mask,
        target=target,
        hidden_states=hidden_states,
        dynamic_lengths=dyn_lengths, 
        past_key_values=past_key_values,
    )

    return plosses, acces, dyn_lengths, training_details

def run_forward(
    args: Namespace,
    eagle3_model: nn.Module,
    data: dict,
    target_model: Optional[Eagle3TargetModel] = None,
    is_online: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    if args.is_vlm:
        plosses, _, acces = eagle3_model(
            input_ids=data["input_ids"].cuda(),
            attention_mask=data["attention_mask"].cuda(),
            loss_mask=data["loss_mask"].cuda(),
            pixel_values=data["pixel_values"].cuda(),
            image_grid_thw=data["image_grid_thw"].cuda(),
        )
    else:
        if is_online:
            input_ids = data["input_ids"].cuda()
            attention_mask = data["attention_mask"].cuda()
            loss_mask = data["loss_mask"].cuda()
            
            # we generate the eagle3 using the target model in an online fashion
            eagle3_data = target_model.generate_eagle3_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
            )
            input_ids = get_dp_data_shard_from_tp(eagle3_data.input_ids)
            attention_mask = get_dp_data_shard_from_tp(eagle3_data.attention_mask)
            loss_mask = get_dp_data_shard_from_tp(eagle3_data.loss_mask)
            target = get_dp_data_shard_from_tp(eagle3_data.target)
            hidden_states = get_dp_data_shard_from_tp(eagle3_data.hidden_states)
            if eagle3_data.kv_cache is not None:
                # Get num_kv_heads from target model config
                # if hasattr(target_model, "model") and hasattr(target_model.model, "config"):
                #     config = target_model.model.config
                # elif hasattr(target_model, "config"):
                #     config = target_model.config
                # else:
                #     raise ValueError("Could not find model config to get num_kv_heads")

                # num_kv_heads = getattr(config, "num_key_value_heads", None)
                # if num_kv_heads is None:
                #     # Fallback for models with different attribute names
                #     num_kv_heads = getattr(config, "num_kv_heads", None)
                # if num_kv_heads is None:
                #     raise ValueError("Could not find num_key_value_heads in model config")
                cache_key, cache_value = get_kv_cache_from_tp(eagle3_data.kv_cache)
                cache_key = get_dp_data_shard_from_tp(cache_key, sp_dim=2)
                cache_value = get_dp_data_shard_from_tp(cache_value, sp_dim=2)
                past_key_values = (cache_key, cache_value)
            else:
                past_key_values = None
        else:
            # we generate the logits using the hidden states loaded from disk
            input_ids = data["input_ids"].cuda()
            attention_mask = data["attention_mask"].cuda()
            loss_mask = data["loss_mask"].cuda()
            hidden_states = data["hidden_state"].cuda()
            target = target_model(data["target"].cuda())
            input_ids, target, loss_mask = target_model.preprocess(
                input_ids, target, loss_mask
            )
            past_key_values = None

        plosses, _, acces, training_details = eagle3_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            loss_mask=loss_mask,
            target=target,
            hidden_states=hidden_states,
            past_key_values=past_key_values,
        )
    return plosses, acces, training_details


def run_backward_and_update(
    args: Namespace, plosses: List[torch.Tensor], optimizer: Optimizer, global_step: int
) -> None:
    ploss_weight = [0.8**i for i in range(len(plosses))]
    ploss = (
        sum([ploss_weight[i] * plosses[i] for i in range(len(plosses))])
        / args.draft_accumulation_steps
    )
    ploss.backward()

    if global_step % args.draft_accumulation_steps == 0:
        optimizer.step()


def record_metrcs(
    args: Namespace,
    accuracies: List[torch.Tensor],
    plosses: List[torch.Tensor],
    global_step: int,
    tracker: Tracker,
    optimizer: Optional[Optimizer] = None,
    training_details: Optional[Dict] = None,
    mode: str = "train",
) -> None:
    logdict = {}

    if mode == "train" and optimizer is not None:
        logdict["train/lr"] = optimizer.get_learning_rate()

    accuracies = torch.stack(accuracies)
    plosses = torch.stack(plosses)

    if accuracies.shape[0] != args.ttt_length and accuracies.shape[0] != args.ttt_length + 1:
        print_on_rank0(
            f"Warning: accuracy length {accuracies.shape[0]} does not match ttt_length {args.ttt_length}"
        )

    dist.all_reduce(accuracies, op=dist.ReduceOp.AVG)
    accuracies = accuracies.cpu().tolist()
    for i in range(len(accuracies)):
        logdict[f"{mode}/acc_{i}"] = accuracies[i]
        print_on_rank0(
            f"Eval - Step {global_step} [{global_step + 1}/{args.num_epochs}], position {i},  Acc: {accuracies[i]:.2f}"
        )
    
    if training_details is not None and "detail_pdiff" in training_details:
        topprob_diff = training_details["detail_pdiff"]
        topprob_diff = torch.stack(topprob_diff)
        dist.all_reduce(topprob_diff, op=dist.ReduceOp.AVG)
        topprob_diff = topprob_diff.cpu().tolist()
        for i in range(len(topprob_diff)):
            logdict[f"{mode}/top1_prob_diff_{i}"] = topprob_diff[i]
            print_on_rank0(
                f"Eval - Step {global_step} [{global_step + 1}/{args.num_epochs}], position {i}, Top1 Prob Diff: {topprob_diff[i]:.2f}"
            )
    
    if training_details is not None and "detail_bce_loss" in training_details:
        bce_loss = training_details["detail_bce_loss"]
        bce_loss = torch.stack(bce_loss)
        dist.all_reduce(bce_loss, op=dist.ReduceOp.AVG)
        bce_loss = bce_loss.cpu().tolist()
        for i in range(len(bce_loss)):
            logdict[f"{mode}/bce_loss_{i}"] = bce_loss[i]
            print_on_rank0(
                f"Eval - Step {global_step} [{global_step + 1}/{args.num_epochs}], position {i}, BCE Loss: {bce_loss[i]:.4f}"
            )
    
    if training_details is not None and "detail_rank_loss" in training_details:
        rank_loss = training_details["detail_rank_loss"]
        rank_loss = torch.stack(rank_loss)
        dist.all_reduce(rank_loss, op=dist.ReduceOp.AVG)
        rank_loss = rank_loss.cpu().tolist()
        for i in range(len(rank_loss)):
            logdict[f"{mode}/rank_loss_{i}"] = rank_loss[i]
            print_on_rank0(
                f"Eval - Step {global_step} [{global_step + 1}/{args.num_epochs}], position {i}, Rank Loss: {rank_loss[i]:.4f}"
            )

    dist.all_reduce(plosses, op=dist.ReduceOp.AVG)
    plosses = plosses.cpu().tolist()
    for i in range(len(plosses)):
        logdict[f"{mode}/ploss_{i}"] = plosses[i]
        print_on_rank0(
            f"Eval - Step {global_step} [{global_step + 1}/{args.num_epochs}], position {i}, pLoss: {plosses[i]}"
        )
    tracker.log(logdict, step=global_step)


def get_dp_data_shard_from_tp(tensor: torch.Tensor, sp_dim: int = 1) -> torch.Tensor:
    """
    Process: TP split -> Pad to Max Len -> SP gather.
    Used for tensors that are split along batch dimension in TP (e.g., hidden_states, logits).
    """
    # 1. TP: Slice the tensor along the batch dimension
    tp_group = get_tp_group()
    tp_size = dist.get_world_size(tp_group)
    tp_rank = dist.get_rank(tp_group)

    local_tp_shard = tensor.chunk(tp_size, dim=0)[tp_rank]

    # 2. SP: Handle dynamic sequence lengths and Gather
    sp_group = get_draft_sp_group()

    if sp_group is not None and dist.get_world_size(sp_group) > 1:
        sp_world_size = dist.get_world_size(sp_group)
        local_seq_len = local_tp_shard.size(sp_dim)

        # Find global max sequence length in SP group
        len_tensor = torch.tensor(
            [local_seq_len], device=local_tp_shard.device, dtype=torch.long
        )
        dist.all_reduce(len_tensor, op=dist.ReduceOp.MAX, group=sp_group)
        max_seq_len = len_tensor.item()

        # Pad local tensor if necessary
        # Shape is [Batch, Seq, Hidden] or [Batch, Seq], and sp_dim=1
        if local_seq_len < max_seq_len:
            pad_size = max_seq_len - local_seq_len

            pad_config = [0] * (local_tp_shard.ndim * 2)

            pad_idx = (local_tp_shard.ndim - 1 - sp_dim) * 2 + 1
            pad_config[pad_idx] = pad_size

            # Pad value: 0 is standard, ensure it matches your pad_token_id logic if needed
            local_tp_shard_padded = nn.F.pad(local_tp_shard, pad_config, value=0)
        else:
            local_tp_shard_padded = local_tp_shard

        gathered_shards = [
            torch.empty_like(local_tp_shard_padded) for _ in range(sp_world_size)
        ]
        dist.all_gather(
            gathered_shards, local_tp_shard_padded.contiguous(), group=sp_group
        )

        return torch.cat(gathered_shards, dim=sp_dim)

    return local_tp_shard


def get_kv_cache_from_tp(
    kv_cache: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reconstruct full KV cache from TP sharded format.

    In TP, each rank holds partial KV heads:
      - local shape: [batch, num_kv_heads/tp_size, seq, head_dim]

    This function:
    1. All-gathers KV heads across TP ranks to reconstruct full KV cache
    2. Chunks the full KV cache by sp_size and takes the corresponding chunk
    3. Gathers along sequence dimension for SP

    Args:
        kv_cache: Tuple of (key_cache, value_cache), each with shape
                  [batch, num_kv_heads/tp_size, seq, head_dim]
        num_kv_heads: Total number of KV heads in the model
        sp_dim: Dimension for sequence parallel gathering (default: 2)

    Returns:
        Tuple of (key_cache, value_cache) with shape [sp_batch, num_kv_heads, seq, head_dim]
    """
    tp_group = get_tp_group()
    tp_size = dist.get_world_size(tp_group)
    tp_rank = dist.get_rank(tp_group)

    key_cache, value_cache = kv_cache

    # Step 1: All-gather KV heads across TP ranks
    # Each rank has [batch, num_kv_heads/tp_size, seq, head_dim]
    # After gather, we get [batch, num_kv_heads, seq, head_dim]
    kv_head_dim = 1  # KV heads dimension is at index 1

    # Prepare containers for gathered KV heads
    gathered_keys = [torch.empty_like(key_cache) for _ in range(tp_size)]
    gathered_values = [torch.empty_like(value_cache) for _ in range(tp_size)]

    # All-gather KV heads from all TP ranks
    dist.all_gather(gathered_keys, key_cache.contiguous(), group=tp_group)
    dist.all_gather(gathered_values, value_cache.contiguous(), group=tp_group)

    # Concatenate along KV head dimension to reconstruct full KV cache
    full_key_cache = torch.cat(gathered_keys, dim=kv_head_dim)
    full_value_cache = torch.cat(gathered_values, dim=kv_head_dim)
    # Now shape is [batch, num_kv_heads, seq, head_dim]

    return (full_key_cache, full_value_cache)


def setup_idk_token(args, draft_model, draft_model_config):
    """
    Add an extra <IDK> output column to draft model lm_head.

    After this:
        lm_head.out_features = draft_vocab_size + 1
        idk_index = last column
    """

    if args.idk_token is None:
        draft_model.register_buffer(
            "idk_index",
            None,
            persistent=True,
        )
        return None

    lm_head = draft_model.lm_head
    assert isinstance(lm_head, nn.Linear)
    assert lm_head.bias is None, "Expected bias=False lm_head"

    old_out = lm_head.out_features
    hidden_size = lm_head.in_features
    device = lm_head.weight.device
    dtype = lm_head.weight.dtype

    # Only <IDK> token need to add a new output column
    # For other existing tokens, no change, just record the idk_index
    # print(args.idk_token)
    if args.idk_token == "<IDK>":
        new_lm_head = nn.Linear(
            hidden_size,
            old_out + 1,
            bias=False,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            new_lm_head.weight[:old_out].copy_(lm_head.weight)

            # IDK init strategy:
            # Option A (recommended): small negative bias → discouraged by default
            new_lm_head.weight[old_out].zero_()

        draft_model.lm_head = new_lm_head

        idk_index = old_out
    else:
        try:
            idk_index = int(args.idk_token)
        except ValueError:
            tokenizer = AutoTokenizer.from_pretrained(
                args.target_model_path, trust_remote_code=args.trust_remote_code
            )
            idk_index = tokenizer.convert_tokens_to_ids(args.idk_token)
            if idk_index is None:
                raise ValueError(
                    f"Cannot find token id for idk_token: {args.idk_token}"
                )
        # Find the corresponding index for draft_model
        if draft_model_config.draft_vocab_size != draft_model_config.vocab_size:
            # draft_model.d2t is a tensor, which define as 
            # d2t = [used_tokens[i] - i for i in range(len(used_tokens))]
            # according to the idk_index, find the correct id in draft vocab
            used_tokens = draft_model.d2t + torch.arange(
                draft_model.d2t.numel(), device=draft_model.d2t.device
            )
            mapping_t2d = {
                int(t.item()): i
                for i, t in enumerate(used_tokens)
            }
            try:
                draft_idk_index = mapping_t2d[idk_index]
            except KeyError:
                raise ValueError(
                    f"idk_index {idk_index} not found in draft vocab"
                )
    
    draft_model.register_buffer(
        "idk_index",
        torch.tensor(idk_index, dtype=torch.long),
        persistent=True,
    )

    draft_model.has_idk_head = True

    print_on_rank0(
        f"[IDK] Added <IDK> head: lm_head {old_out} → {old_out + 1}, "
        f"idk_index={idk_index}"
    )

    return idk_index

def main():
    # ================================================
    # 1. Initialize
    # ================================================
    parser, args = parse_args()
    set_seed(args.seed)
    init_distributed(
        timeout=args.dist_timeout,
        tp_size=args.tp_size,
        sp_ring_size=args.sp_ring_size,
        sp_ulysses_size=args.sp_ulysses_size,
    )
    is_online = (
        args.train_data_path is not None and args.train_hidden_states_path is None
    )

    # if args.ttt_length != 1:
    #     print_with_rank(
    #         f"TTT is disabled; overriding ttt_length {args.ttt_length} -> 1"
    #     )
    #     args.ttt_length = 1

    sanity_check(args)
    print_args_with_dots(args)
    print_with_rank("Initialized distributed environment")

    # ================================================
    # 2. Build models
    # ================================================
    draft_model_config, draft_model = build_draft_model(args)
    target_model, processor = build_target_model(args, draft_model_config, is_online)

    # ================================================
    # 3. Build dataloader
    # ================================================
    train_dataloader, vocab_mapping_path, eval_dataloader = build_dataloaders(
        args, draft_model_config, processor
    )

    # we load the vocab mapping then
    # if draft model vocab size == target model vocab size, we maintain a simple 1-1 mapping
    # print(draft_model_config)
    if draft_model_config.draft_vocab_size != draft_model_config.vocab_size:
        draft_model.load_vocab_mapping(vocab_mapping_path)
        print_with_rank("Loaded vocab mapping")
    else:
        draft_model.load_vocab_mapping(None)
        print_with_rank("Draft vocab size matches target vocab size, loaded identity mapping")
    
    if args.use_dynamic_length_training:
        setup_idk_token(args, draft_model, draft_model_config)

    # Calculate total steps if not provided
    if args.total_steps is None:
        steps_per_epoch = math.ceil(
            len(train_dataloader) / args.draft_accumulation_steps
        )
        args.total_steps = args.num_epochs * steps_per_epoch
        print_with_rank(
            f"Auto-calculated total_steps: {args.total_steps} (num_epochs={args.num_epochs} * steps_per_epoch={steps_per_epoch})"
        )
    else:
        print_with_rank(f"Using provided total_steps: {args.total_steps}")

    # ================================================
    # 4. Build Eagle3 model
    # ================================================
    if (
        args.is_vlm
        and getattr(draft_model_config, "target_model_type", None) == "qwen2_5_vl"
    ):
        eagle3_model = QwenVLOnlineEagle3Model(
            target_model=target_model,
            draft_model=draft_model,
            processor=processor,
            length=args.ttt_length,
            attention_backend=args.attention_backend,
        )
    else:
        eagle3_model = OnlineEagle3Model(
            draft_model=draft_model,
            length=args.ttt_length,
            attention_backend=args.attention_backend,
        )

    eagle3_model = FSDP(
        eagle3_model,
        use_orig_params=True,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        ),
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
        process_group=dist.group.WORLD,  # the draft model should run dp for all processes
    )
    print_with_rank("Initialized Eagle3 FSDP model")

    # ================================================
    # 5. Build optimizer and scheduler
    # ================================================
    optimizer = BF16Optimizer(
        draft_model,
        lr=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        warmup_ratio=args.warmup_ratio,
        total_steps=args.total_steps,
    )
    print_with_rank("Initialized optimizer and scheduler")

    # ================================================
    # 6. Build tracker
    # ================================================
    tracker = build_tracker(args, parser)
    global_step = 0
    start_epoch = 0
    dist.barrier()

    last_time = time.time()

    # ================================================
    # 7. Start training
    # ================================================
    print_on_rank0(f"Starting training from epoch {start_epoch}")

    for epoch in range(start_epoch, args.num_epochs):
        # Run training
        train_dataloader.sampler.set_epoch(epoch + 1)
        draft_model.train()

        if dist.get_rank() == 0:
            progress_bar = tqdm(
                train_dataloader, desc=f"Training Epoch {epoch}", leave=True
            )
        else:
            progress_bar = train_dataloader

        for data in progress_bar:
            global_step += 1

            # ================================================
            # 7.0 Profiling
            # ================================================
            if args.profile:
                # we add the step by 1 to align with global step
                if global_step == args.profile_start_step + 1:
                    print("Start profile")
                    torch_profiler = torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        with_stack=True,
                        record_shapes=args.profile_record_shapes,
                    )
                    torch_profiler.start()
                if global_step == args.profile_start_step + args.profile_num_steps + 1:
                    output_path = os.path.join(
                        args.output_dir,
                        f"profile_rank{torch.distributed.get_rank()}_{time.time()}.trace.json.gz",
                    )
                    print(f"End profile {output_path=}")
                    torch_profiler.stop()
                    torch_profiler.export_chrome_trace(output_path)

            # ================================================
            # 7.1 Training Step
            # ================================================
            if args.use_dynamic_length_training:
                plosses, acces, dynamic_length, training_details = run_forward_dynamic_length(
                    args, eagle3_model, data, target_model, is_online
                )
            else:
                plosses, acces, training_details = run_forward(
                    args, eagle3_model, data, target_model, is_online
                )
            run_backward_and_update(args, plosses, optimizer, global_step)

            # log training metrics
            if global_step % (args.log_interval * args.draft_accumulation_steps) == 0:
                record_metrcs(
                    args,
                    acces,
                    plosses,
                    global_step // args.draft_accumulation_steps,
                    tracker,
                    optimizer,
                    training_details,
                    mode="train",
                )

            if dist.get_rank() == 0:
                time_per_step = time.time() - last_time
                last_time = time.time()
                avg_loss = sum(pl for pl in plosses) / len(plosses)
                if len(acces) == args.ttt_length + 1:
                    acces = acces[:-1]
                avg_acc = sum(acces) / len(acces)
                progress_bar.set_postfix(
                    {
                        "loss": f"{avg_loss:.2f}",
                        "acc": f"{avg_acc:.2f}",
                        "time": f"{time_per_step:.2f}s",
                    }
                )

            # ================================================
            # 7.2 Evaluation Step
            # ================================================
            if (
                args.eval_data_path is not None
                and global_step % args.eval_interval == 0
            ):
                # Run evaluation
                draft_model.eval()
                eval_acces = [[] for _ in range(eagle3_model.length)]
                eval_plosses = [[] for _ in range(eagle3_model.length)]

                for data in tqdm(eval_dataloader, desc=f"Evaluating Epoch {epoch}"):
                    if args.use_dynamic_length_training:
                        with torch.no_grad():
                            plosses, acces, _ = run_forward_dynamic_length(
                                args, eagle3_model, data, target_model, is_online
                            )
                            eval_acces = [
                                eval_acces[i] + [acces[i]] for i in range(len(acces))
                            ]
                            eval_plosses = [
                                eval_plosses[i] + [plosses[i]] for i in range(len(plosses))
                            ]
                    else:
                        with torch.no_grad():
                            plosses, acces = run_forward(
                                args, eagle3_model, data, target_model, is_online
                            )
                            eval_acces = [
                                eval_acces[i] + [acces[i]] for i in range(len(acces))
                            ]
                            eval_plosses = [
                                eval_plosses[i] + [plosses[i]] for i in range(len(plosses))
                            ]

                # compute average over all minibatches
                eval_acces = [torch.stack(acc).mean() for acc in eval_acces]
                eval_plosses = [torch.stack(pl).mean() for pl in eval_plosses]

                record_metrcs(
                    args,
                    eval_acces,
                    eval_plosses,
                    global_step,
                    tracker,
                    mode="eval",
                )

            # ================================================
            # 7.3 Save Checkpoints
            # ================================================
            if global_step % args.save_interval == 0:
                # Save the model
                save_checkpoints(args, epoch, global_step, eagle3_model, optimizer)

            if args.max_num_steps is not None and global_step >= args.max_num_steps:
                break

        if args.max_num_steps is not None and global_step >= args.max_num_steps:
            break

    # Save final checkpoint if training ended without saving
    if global_step % args.save_interval != 0:
        print_on_rank0(
            f"Training completed at step {global_step}, saving final checkpoint..."
        )
        save_checkpoints(args, epoch, global_step, eagle3_model, optimizer)

    # Close the tracker
    tracker.close()
    destroy_distributed()


if __name__ == "__main__":
    main()
