"""Bridge the official pMF Torch network and JAX training assets."""

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import math
import re
import sys

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class PMFProfile:
    model: str
    p_mean: float
    noise: float
    perceptual_max_t: float
    omega: float
    guidance_min: float
    guidance_max: float


PROFILES = {
    "L/32": PMFProfile("pmfDiT_L_32", 0.0, 4.0, 0.6, 7.5, 0.2, 0.6),
    "B/32": PMFProfile("pmfDiT_B_32", 0.8, 2.0, 0.8, 6.5, 0.1, 0.7),
}


@contextmanager
def upstream_imports(root, *extra):
    # Both upstream branches use absolute imports named models and utils.
    prefixes = {"models", "utils", *extra}
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in prefixes}
    sys.path.insert(0, str(root))
    try:
        yield
    finally:
        sys.path.pop(0)
        for key in list(sys.modules):
            if key.split(".")[0] in prefixes:
                del sys.modules[key]
        sys.modules.update(saved)


def load_model(torch_root, checkpoint, profile):
    from flax.training import checkpoints
    from flax.traverse_util import flatten_dict
    from orbax.checkpoint import PyTreeCheckpointer

    with upstream_imports(torch_root):
        architecture = importlib.import_module("models.pmfDiT")
    net = getattr(architecture, profile.model)(eval_mode=False)
    markers = ("_METADATA", "manifest.ocdbt", "_sharding", "checkpoint")
    if checkpoint.is_dir() and any((checkpoint / name).is_file() for name in markers):
        checkpointer = PyTreeCheckpointer()
        try:
            state = checkpointer.restore(str(checkpoint))
        finally:
            checkpointer.close()
    else:
        state = checkpoints.restore_checkpoint(str(checkpoint), target=None)
    if not isinstance(state, dict) or "params" not in state or "ema_params" not in state:
        raise ValueError("Expected the extracted official full Flax checkpoint.")
    source = {".".join(path): value for path, value in flatten_dict(state["params"]["net"]).items()}
    del state
    converted = {}
    used = set()
    for name, tensor in net.state_dict().items():
        if name == "rope_freqs":
            converted[name] = tensor
            continue
        key = re.sub(r"^(shared_blocks|u_heads|v_heads)\.(\d+)\.", r"\1_\2.", name)
        key = re.sub(r"\.mlp\.(0|2)\.", r".mlp.layers_\1.", key)
        if key.endswith("._flax_embedding.weight"):
            key = key.replace("._flax_embedding.weight", ".embedding")
            transform = lambda x: x.squeeze(0)
        elif key.endswith(".weight"):
            key = key.removesuffix(".weight") + ".kernel"
            transform = {1: lambda x: x, 2: lambda x: x.T,
                         4: lambda x: x.transpose(3, 2, 0, 1)}[tensor.ndim]
        else:
            transform = lambda x: x
        if key not in source:
            raise KeyError(f"Official checkpoint parameter missing: {key} ({name})")
        value = transform(np.asarray(source[key], dtype=np.float32))
        if value.shape != tuple(tensor.shape):
            raise ValueError(f"Shape mismatch for {name}: {value.shape} vs {tuple(tensor.shape)}")
        converted[name] = torch.from_numpy(value.copy())
        used.add(key)
    if used != set(source):
        raise ValueError(f"Unused Flax parameters: {sorted(set(source) - used)}")
    net.load_state_dict(converted, strict=True)
    return net


class LoRA(nn.Module):
    def __init__(self, base, rank=32):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(base._flax_linear.weight.new_empty(rank, base.in_features))
        self.b = nn.Parameter(self.a.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + torch.nn.functional.linear(torch.nn.functional.linear(x, self.a), self.b)


def add_lora(net):
    net.requires_grad_(False)
    for block in (*net.shared_blocks, *net.u_heads, *net.v_heads):
        for layer, names in ((block.attn, ("q_proj", "k_proj", "v_proj", "out_proj")),
                             (block.mlp, ("w1", "w2", "w3"))):
            for name in names:
                setattr(layer, name, LoRA(getattr(layer, name)))
    return {name: p for name, p in net.named_parameters() if p.requires_grad}


def load_perceptual(jax_root, profile):
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from transformers import ConvNextV2ForImageClassification

    with upstream_imports(jax_root):
        convnext = importlib.import_module("models.convnext")
        aux = importlib.import_module("utils.auxloss_util")

        def convnext_without_cache_deletion():
            net = convnext.ConvNextBase()
            params = net.init(jax.random.PRNGKey(0), jnp.ones((1, 224, 224, 3)))
            weights = ConvNextV2ForImageClassification.from_pretrained("facebook/convnextv2-base-22k-224")
            return net, convnext.convert_weights_to_jax(params, weights.state_dict(), hf=True)

        aux.load_convnext_jax_model = convnext_without_cache_deletion
        original = aux.init_auxloss(SimpleNamespace(model=SimpleNamespace(lpips=True, convnext=True)))

    def objective(pred, target, t, key):
        lpips, conv = original(pred, target, key)
        lpips = jnp.where(t < profile.perceptual_max_t, lpips, 0.)
        conv = jnp.where(t < profile.perceptual_max_t, conv, 0.)
        lpips = lpips / jax.lax.stop_gradient(lpips + 0.01)
        conv = conv / jax.lax.stop_gradient(conv + 0.01)
        return (0.4 * lpips + 0.1 * conv).mean()

    value = jax.jit(objective)
    value_grad = jax.jit(jax.value_and_grad(objective))

    def evaluate(pred, target, t, seed):
        args = (pred.detach().permute(0, 2, 3, 1).cpu().numpy(),
                target.permute(0, 2, 3, 1).cpu().numpy(), t.cpu().numpy(), jax.random.PRNGKey(seed))
        if not pred.requires_grad:
            return pred.new_tensor(float(value(*args)))
        result, grad = value_grad(*args)
        tangent = torch.from_numpy(np.asarray(grad).copy()).to(pred).permute(0, 3, 1, 2)
        return pred.new_tensor(float(result)) + ((pred - pred.detach()) * tangent).sum()

    return evaluate


def meanflow_loss(net, x, perceptual, rng, diagonal, dropped, seed, profile):
    n = len(x)
    rand = lambda: torch.rand(n, device=x.device, generator=rng)
    normal = torch.randn((2, n), device=x.device, generator=rng)
    t, r = (0.8 * normal + profile.p_mean).sigmoid()
    r = torch.where(diagonal, t, r)
    t, r = torch.maximum(t, r), torch.minimum(t, r)
    wide = lambda v: v[:, None, None, None]
    noise = profile.noise * torch.randn(x.shape, device=x.device, generator=rng)
    z = torch.lerp(x, noise, wide(t))
    instantaneous = (z - x) / wide(t.clamp_min(0.05))
    one, zero = torch.ones_like(t), torch.zeros_like(t)
    lo = torch.where(diagonal, zero, 0.5 * rand())
    hi = torch.where(diagonal, one, 0.5 + 0.5 * rand())
    w = (rand() * math.log(8)).exp()
    active_w = torch.where((t >= lo) & (t <= hi), w, one)
    labels = torch.full((n,), 821, device=x.device, dtype=torch.long)
    null = torch.full_like(labels, 1000)
    with torch.no_grad():
        uncond = net(z, t, zero, one, zero, one, null)[1]
        conditioned = net(z, t, zero, w, zero, one, labels)[1]
        direction = net(z, t, zero, active_w, zero, one, labels)[1]
        guide = torch.where(diagonal, w, active_w)
        target_v = instantaneous + wide(1 - 1 / guide) * (direction - uncond)
        target_v = torch.where(wide(diagonal),
                               instantaneous + wide(1 - 1 / w) * (conditioned - uncond), target_v)
        labels = torch.where(dropped, null, labels)
        target_v = torch.where(wide(dropped), instantaneous, target_v)

        def average(state, time):
            return net(state, time, time - r, w, lo, hi, labels)[0]

        _, derivative = torch.func.jvp(average, (z, t), (direction, one))
    u, v = net(z, t, t - r, w, lo, hi, labels)
    error_u = (u + wide(t - r) * derivative - target_v).square().flatten(1).sum(1)
    error_v = (v - target_v).square().flatten(1).sum(1)
    balanced = (error_u / (error_u.detach() + 0.01) + error_v / (error_v.detach() + 0.01)).mean()
    aux = (perceptual(z - wide(t) * u, x, t, seed)
           if (t < profile.perceptual_max_t).any().item() else x.new_zeros(()))
    return balanced + aux, torch.stack((error_u.mean() / x[0].numel(),
                                         error_v.mean() / x[0].numel(), aux.detach()))
