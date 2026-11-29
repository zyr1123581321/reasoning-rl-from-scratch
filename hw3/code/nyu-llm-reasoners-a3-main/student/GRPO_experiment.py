from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel                          
from vllm.model_executor import set_random_seed as vllm_set_random_seed
import torch 
import torch.optim as optim
import wandb
from unittest.mock import patch
from student.SFT import (
    masked_normalize, 
)
from student.GRPO import (
    compute_group_normalized_rewards,
    compute_naive_policy_gradient_loss,
    compute_grpo_clip_loss,
    compute_policy_gradient_loss,
    masked_mean,
    grpo_microbatch_train_step,
)
import random

from pathlib import Path

from datasets import load_dataset, load_from_disk
from tqdm import tqdm
from vllm import LLM, SamplingParams

from student.drgrpo_grader import question_only_reward_fn


def load_prompt(name: str = "intellect") -> str:
    path = Path(__file__).parent / "prompts" / f"{name}.prompt"
    return path.read_text()



def train_step(model, tokenizer, all_prompts, all_outputs, optimizer, batch_size, gradient_accumulation_steps, device):
    """
        One full training step = one optimizer update.
    """
    microbatch_size = batch_size // gradient_accumulation_steps
    
    # 3a. Sample a batch of question-response pairs
    indices = random.sample(range(len(all_prompts)), batch_size)
    
    optimizer.zero_grad()
    total_loss = 0

    for mb in range(gradient_accumulation_steps):
        mb_start = mb * microbatch_size
        mb_end = mb_start + microbatch_size
        mb_indices = indices[mb_start:mb_end]
        prompt_strs = [all_prompts[i] for i in mb_indices]
        output_strs = [all_outputs[i] for i in mb_indices]

        # 3b. Tokenize them using tokenize_prompt_and_output
        batch = tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer)
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        response_mask = batch["response_mask"].to(device)

        # 3c. Get lob probs using get_response_log_probs
        policy_log_probs = get_response_log_probs(model,
                            input_ids,
                            labels,
                            return_token_entropy = False)["log_probs"]
        # 3d. Compute loss and update using sft_microbatch_train_step

        loss, metadata = sft_microbatch_train_step(policy_log_probs,
                                response_mask,
                                gradient_accumulation_steps
                                )

        total_loss += loss.item()
        
    # 3e. Step optimizer  every gradient_accumulation_step microbatches.

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()
    return total_loss    


def init_vllm(model_id: str, device: str, seed: int, gpu_memory_utilization: float = 0.85):
    """
    Start the inference process, here we use vLLM to hold a model on
    a GPU separate from the policy.
    """
    vllm_set_random_seed(seed)

# Monkeypatch from TRL:
# https://github.com/huggingface/trl/blob/
# 22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py
# Patch vLLM to make sure we can
# (1) place the vLLM model on the desired device (world_size_patch) and
# (2) avoid a test that is not designed for our setting (profiling_patch).

    world_size_patch = patch("torch.distributed.get_world_size", return_value=1)
    profiling_patch = patch(
        "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
        return_value=None
    )
    with world_size_patch, profiling_patch:
        return LLM(
        model=model_id,
        device=device,
        dtype=torch.bfloat16,
        enable_prefix_caching=True,
        gpu_memory_utilization=gpu_memory_utilization,
        )
    
def load_policy_into_vllm_instance(policy: PreTrainedModel, llm: LLM):
    """
    Copied from https://github.com/huggingface/trl/blob/
    22759c820867c8659d00082ba8cf004e963873c1/trl/trainer/grpo_trainer.py#L670.
    """
    state_dict = policy.state_dict()
    llm_model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    llm_model.load_weights(state_dict.items())

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--loss-type", default="reinforce_with_baseline")
    parser.add_argument("--epochs-per-rollout-batch", type=int, default=1)  # Off-policy
    parser.add_argument("--train-batch-size", type=int, default=64) # On-policy                                                                                   4
    parser.add_argument("--n-grpo-steps", type=int, default=200) # On-policy                                                                                   4
    parser.add_argument("--use-std-normalization", type=bool, default=True) # On-policy                                                                                   4
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--eval-interval", type=int, default=30)
    parser.add_argument("--output-dir", default="checkpoints/sft")

    args = parser.parse_args()

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.lr,
        weight_decay=0.0,
        betas=(0.9, 0.95),
    )

    advantage_eps: float = 1e-6
    rollout_batch_size: int = 16
    group_size: int = 8
    sampling_temperature: float = 0.7
    sampling_min_tokens: int = 4
    sampling_max_tokens: int = 1024
    gradient_accumulation_steps: int = 128
    
    assert args.train_batch_size % gradient_accumulation_steps == 0, (
        "train_batch_size must be divisible by gradient_accumulation_steps"
    )
    micro_train_batch_size = args.train_batch_size // gradient_accumulation_steps

    assert rollout_batch_size % group_size == 0, (
        "rollout_batch_size must be divisible by group_size"
    )
    n_prompts_per_rollout_batch = rollout_batch_size // group_size

    assert args.train_batch_size >= group_size, (
        "train_batch_size must be greater than or equal to group_size"
    )
    n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size



    # Load Countdown dataset
    countdown_train = load_from_disk("data/countdown/dataset/train")
    countdown_test = load_from_disk("data/countdown/dataset/test")
    prompt_template = load_prompt("countdown")


    # 3. Set up the training loop 
    llm = init_vllm(model_id=args.model,
            device="cuda:1", 
            seed=42, 
            gpu_memory_utilization=args.gpu_memory_utilization)

    wandb.init(
        project="grpo-experiment",  # Name of your W&B project
        config={# Optional: hyperparameters & metadata
            "learning_rate": args.lr,
            "loss-type": args.loss_type,
            "epochs_per_rollout_batch": args.epochs_per_rollout_batch,
            "train_batch_size": args.train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "n_grpo_steps": args.n_grpo_steps,
            "use_std_normalization": args.use_std_normalization,
            "eval_interval": args.eval_interval,
            "num_examples": args.max_examples
        },
    )

    # Setup wandb metrics
    wandb.define_metric("train_step") # the x-axis for training
    wandb.define_metric("eval_step") # the x-axis for evaluation
    # everything that starts with train/ is tied to train_step
    wandb.define_metric("train/*", step_metric="train_step")
    # everything that starts with eval/ is tied to eval_step
    wandb.define_metric("eval/*", step_metric="eval_step")

    # Training
    model.train()




    
    
if __name__ == "__main__":
    main()


