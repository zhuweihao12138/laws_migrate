"""Independent intervention state, including populated Adam moments and all RNGs."""
import copy
import random

import numpy as np
import torch


def clone_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: clone_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(clone_cpu(item) for item in value)
    return copy.deepcopy(value)


def equal_tree(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.shape == right.shape and torch.equal(left.cpu(), right.cpu())
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_tree(a, b) for a, b in zip(left, right))
    return left == right


def rng_state():
    return clone_cpu(dict(python=random.getstate(), numpy=np.random.get_state(),
                          torch=torch.get_rng_state(),
                          cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []))


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


class Snapshot:
    def __init__(self, model, optimizer, scheduler=None, actor=None):
        self.parameters = {k: clone_cpu(v) for k, v in model.named_parameters()}
        self.buffers = {k: clone_cpu(v) for k, v in model.named_buffers()}
        self.optimizer = clone_cpu(optimizer.state_dict())
        self.scheduler = clone_cpu(scheduler.state_dict()) if scheduler else None
        self.rng = rng_state()
        self.modes = {k: v.training for k, v in model.named_modules()}
        self.config = copy.deepcopy(actor.config) if actor is not None else None

    @torch.no_grad()
    def restore(self, model, optimizer, scheduler=None, actor=None):
        for k, v in model.named_parameters():
            if v.shape != self.parameters[k].shape:
                raise RuntimeError(f"FSDP shard shape changed for {k}: restore refused")
            v.copy_(self.parameters[k])
        for k, v in model.named_buffers():
            v.copy_(self.buffers[k])
        optimizer.load_state_dict(clone_cpu(self.optimizer))
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.load_state_dict(copy.deepcopy(self.scheduler))
        for k, v in model.named_modules():
            v.training = self.modes[k]
        if actor is not None:
            actor.config = copy.deepcopy(self.config)
        restore_rng(self.rng)
        return self.check(model, optimizer, scheduler, actor)

    def check(self, model, optimizer, scheduler=None, actor=None):
        delta = max((float((v.detach().cpu() - self.parameters[k]).abs().max()) if v.numel() else 0.0
                     for k, v in model.named_parameters()), default=0.0)
        result = dict(parameter_max_abs_delta=delta,
                      buffers_equal=all(torch.equal(v.detach().cpu(), self.buffers[k]) for k, v in model.named_buffers()),
                      optimizer_equal=equal_tree(clone_cpu(optimizer.state_dict()), self.optimizer),
                      scheduler_equal=scheduler is None or equal_tree(scheduler.state_dict(), self.scheduler),
                      rng_equal=equal_tree(rng_state(), self.rng),
                      modes_equal=self.modes == {k: v.training for k, v in model.named_modules()},
                      config_equal=actor is None or actor.config == self.config)
        result["restored"] = delta == 0 and all(v for k, v in result.items() if k != "parameter_max_abs_delta")
        return result
