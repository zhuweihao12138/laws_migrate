"""Multi-GPU diagnostic smoke test; run with torchrun, optionally on a local model."""

import argparse
from copy import deepcopy
import math
import os
from functools import partial

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

from verl import DataProto
from verl.utils.gradient_diagnostics import JointGradientSession, measure_pair, measure_single_batch, reduce_scalars, rng_state, validate_diagnostics
from verl.workers.actor.dp_actor import DataParallelPPOActor


def config(paw=False, use_v3=False):
    return OmegaConf.create({
        "strategy": "fsdp", "gradient_diagnostics": {"enabled": True},
        "use_remove_padding": False, "use_torch_compile": False, "ulysses_sequence_parallel_size": 1,
        "paw": {"enabled": paw or use_v3, "loss_type": "use_v3" if use_v3 else "cmae", "cmae_threshold": .2,
                "loss_coefficient": .7, "reward_adaptive": not use_v3,
                "use_weight": {"enabled": use_v3, "method": "v3" if use_v3 else "legacy"}},
        "observation_prediction": {"enabled": True, "loss_coefficient": 0.3},
        "ppo_mini_batch_size": 2, "ppo_micro_batch_size_per_gpu": 1, "ppo_epochs": 1,
        "use_dynamic_bsz": False, "use_kl_loss": True, "kl_loss_type": "low_var_kl", "kl_loss_coef": .01,
        "clip_ratio": .2, "clip_ratio_low": .2, "clip_ratio_high": .2, "entropy_coeff": .01,
        "loss_agg_mode": "token-mean", "policy_loss": {"loss_mode": "vanilla"}, "grad_clip": 1.,
    })


def batch(actor, offset, rows=2, micro=1):
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    ids = (torch.arange(rows * 6, device=device).reshape(rows, 6) + 1 + offset) % 30
    tensors = dict(input_ids=ids, responses=ids[:, -4:], attention_mask=torch.ones_like(ids),
                   position_ids=torch.arange(6, device=device).expand(rows, -1),
                   advantages=(torch.linspace(.2, 1.8, rows, device=device) - offset * .3).unsqueeze(1).expand(-1, 4),
                   world_model_mask=torch.tensor([[0., 0., 0., 0., 1., 1.]] * rows, device=device),
                   wm_obs_mask_resp=torch.tensor([[0., 0., 1., 1.]] * rows, device=device))
    data = DataProto.from_dict(tensors, meta_info=dict(temperature=1., actor_ppo_mini_batch_size_per_rank=rows,
        task_runtime={"actor_ppo_micro_batch_size_per_gpu": micro}))
    if actor.config.paw.use_weight.enabled:
        # Test diagnostic backward with fixed, detached strengths; the real
        # attention-probe path is exercised separately by the v3 integration tests.
        data.batch["wm_use_token_resp"] = torch.tensor([[0., 0., .02, .1]] * rows, device=device)
    elif actor.config.paw.enabled:
        data.batch["wm_ep_group_mean"] = torch.linspace(0, 10, rows, device=device)
        data.meta_info["wm_ep_rmax"] = 10.0
    with torch.no_grad():
        _, log_prob = actor._forward_micro_batch(data.batch, temperature=1.)
    data.batch["old_log_probs"] = log_prob.clone()
    data.batch["ref_log_prob"] = log_prob.clone() - .1
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path")
    parser.add_argument("--short-micro-batches", action="store_true")
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument("--paw", action="store_true")
    methods.add_argument("--paw-use-v3", action="store_true")
    methods.add_argument("--obs-only", choices=("alfworld", "webshop"))
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    actor_config = config(paw=args.paw, use_v3=args.paw_use_v3)
    validate_diagnostics(actor_config, dist.get_world_size())
    torch.manual_seed(19)
    if args.model_path:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16,
                                                    attn_implementation="sdpa", local_files_only=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, attention_dropout=0.0))
        # Force a trailing flat-parameter padding element on one rank.
        model.register_parameter("diagnostic_unused", torch.nn.Parameter(torch.zeros(3)))
    reference_model = deepcopy(model).cuda() if not args.model_path else None
    model = FSDP(model.cuda(), use_orig_params=False, device_id=local_rank,
                 auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen2DecoderLayer}),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
    actor = DataParallelPPOActor(actor_config, model, torch.optim.AdamW(model.parameters(), lr=1e-5))
    if args.short_micro_batches:
        batches = [(batch(actor, k, rows=18 - k, micro=8),
                    batch(actor, k + 1, rows=17 + k, micro=6)) for k in range(2)]
    else:
        batches = [(batch(actor, k), batch(actor, k + 1)) for k in range(2)]
    before = [p.detach().cpu().clone() for p in model.parameters()]
    state = rng_state()
    obs_by_task = {task: args.obs_only in (None, task) for task in ("alfworld", "webshop")}
    session = JointGradientSession(obs_by_task)
    for a, w in batches:
        for task, data in (("alfworld", a), ("webshop", w)):
            data.meta_info["task_runtime"]["observation_prediction_enabled"] = obs_by_task[task]
            if not obs_by_task[task]:
                del data.batch["world_model_mask"]
                del data.batch["wm_obs_mask_resp"]
        detail = measure_pair(actor, a, w, session)
        if args.obs_only:
            assert len(detail["components"]) == 7  # Five measured gradients and two combined gradients.
            for task, enabled in obs_by_task.items():
                assert detail["tasks"][task]["action_tokens"] > 0
                assert (detail["tasks"][task]["obs_tokens"] > 0) == enabled
    result = session.summary()
    if not args.paw and not args.paw_use_v3:
        for task, data in zip(("alfworld", "webshop"), batches[0]):
            details, single = measure_single_batch(actor, data, task, obs_by_task[task])
            assert len(details) == 1
            for component in session.parts_by_task[task]:
                key = f"{task}/{component}"
                assert math.isclose(single["components"][key]["mean_gradient_norm"],
                                    session.moments[key].norms[0], rel_tol=1e-6, abs_tol=1e-7)
    if args.obs_only:
        for task, enabled in obs_by_task.items():
            item = result["comparisons"][f"norm_ratio/{task}/obs_over_grpo"]
            assert item["valid_count"] == (len(batches) if enabled else 0)
            if not enabled:
                assert item["reason"] == "not_applicable"
    assert torch.equal(torch.get_rng_state(), state[2])
    assert torch.equal(torch.cuda.get_rng_state(), state[3][local_rank])
    assert not actor.actor_optimizer.state
    assert all(p.grad is None and torch.equal(p.detach().cpu(), saved) for p, saved in zip(model.parameters(), before))
    for name, values in result["components"].items():
        task, part = name.split("/")
        assert values["valid"] == (part != "obs" or obs_by_task[task])
    if reference_model is not None:
        reference = DataParallelPPOActor(deepcopy(actor_config), reference_model,
                                         torch.optim.AdamW(reference_model.parameters(), lr=1e-5))
        oracle = {key: [] for key in session.moments}
        oracle["joint/total"] = []
        oracle["joint/grpo"] = []
        for a, w in batches:
            pair = {}
            for task, data in (("alfworld", a), ("webshop", w)):
                for part in session.parts_by_task[task]:
                    reference._diagnostic_loss_hook = lambda components, *_unused, part=part, **kwargs: (
                        components["obs_ce"] * (.7 if args.paw or args.paw_use_v3 else .3) if part == "obs" else components[part])
                    reference_data = deepcopy(data)
                    reference.config.observation_prediction.enabled = obs_by_task[task]
                    reference_data.meta_info["task_runtime"].pop("observation_prediction_enabled")
                    # Use one unsplit micro batch as an independent weighting reference.
                    reference_data.meta_info["task_runtime"]["actor_ppo_micro_batch_size_per_gpu"] = len(data)
                    reference.update_policy(reference_data, optimizer_step=False, zero_grad=True)
                    gradient = torch.cat([p.grad.detach().float().flatten().cpu() if p.grad is not None
                                          else torch.zeros(p.numel()) for p in reference_model.parameters()])
                    pair[f"{task}/{part}"] = gradient
                    oracle[f"{task}/{part}"].append(gradient)
            oracle["joint/total"].append(.5 * (pair["alfworld/total"] + pair["webshop/total"]))
            oracle["joint/grpo"].append(.5 * (pair["alfworld/grpo"] + pair["webshop/grpo"]))
        for key, values in oracle.items():
            matrix = torch.stack(values).double()
            if key in ("joint/total", "joint/grpo"):
                clipped = matrix / matrix.norm(dim=1, keepdim=True).clamp_min(1.)
                stats = result["components"][key]
                assert math.isclose(stats["clipped_mean_gradient_norm"], clipped.mean(0).norm().item(),
                                    rel_tol=.025, abs_tol=1e-4)
                assert math.isclose(stats["clipped_variance_trace"], clipped.var(0).sum().item(),
                                    rel_tol=.04, abs_tol=1e-4)
                relative = clipped.var(0).sum() / clipped.mean(0).square().sum()
                assert math.isclose(stats["clipped_relative_variance"], relative.item(), rel_tol=.08, abs_tol=1e-4)
            mean_norm = float(matrix.mean(0).norm())
            variance = float(((matrix - matrix.mean(0)) ** 2).sum())
            actual = result["components"][key]
            assert math.isclose(actual["mean_gradient_norm"], mean_norm, rel_tol=.025, abs_tol=1e-4), (key, actual, mean_norm)
            assert math.isclose(actual["variance_trace"], variance, rel_tol=.04, abs_tol=1e-4), (key, actual, variance)
        # Padding can exist only on the final rank, even when there are more than two ranks.
        padding = sum(int(getattr(p, "_shard_numel_padded", 0)) for p in model.parameters())
        assert reduce_scalars([padding])[0] > 0
    # The real joint update remains operational after the diagnostic round.
    a, w = batches[0]
    actor.update_policy(a, optimizer_step=False, zero_grad=True, loss_scale=.5)
    actor.update_policy(w, optimizer_step=True, zero_grad=False, loss_scale=.5)
    assert actor._gradient_update_records[0]["successful"]
    if args.obs_only and reference_model is not None:
        norm = actor._gradient_update_records[0]["grad_norm"]
        assert math.isclose(norm, oracle["joint/total"][0].norm().item(), rel_tol=.025, abs_tol=1e-4)
        after = [p.detach().cpu().clone() for p in model.parameters()]
        with torch.no_grad():
            for p, saved in zip(model.parameters(), before):
                p.copy_(saved)
        actor.actor_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        actor.update_policy(a, optimizer_step=False, zero_grad=True, loss_scale=.5)
        actor.update_policy(w, optimizer_step=True, zero_grad=False, loss_scale=.5)
        for p, expected in zip(model.parameters(), after):
            torch.testing.assert_close(p.detach().cpu(), expected, rtol=0, atol=1e-7)
    if dist.get_rank() == 0:
        print("PASS: fixed-parameter diagnostics, shard reductions, state restoration and native joint update", flush=True)
        print(result["metrics"], flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
