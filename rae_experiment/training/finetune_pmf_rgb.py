"""Fine-tune official pMF on the original RF100 RGB splits."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.utils import save_image

from ..any_to_any.data import build_manifest
from ..any_to_any.metrics import frechet, pixels
from . import pmf_official
from . import pmf_torch_backend
from .pmf_official import PROFILES, add_lora, load_model, load_perceptual, meanflow_loss


# Earlier compatible revisions use the same optimizer, EMA and effective objective.
PREVIOUS_CODE_SHA256 = (
    "4cbb5f40c9747869e63710c4ed5c1ba9dd7315abec317b3ea97c11c7437418d2",
    "07a27b564e0912d4ae2116c72ec74857d1c4cf4f02334be5b8e558ba836152db",
    "c579d4232efa09166a656b6152262f12b6f778d463bceaee7b8ef98305742a30",
)


class RF100RGB(Dataset):
    def __init__(self, root, rows):
        self.paths = [root / row[0] for row in rows]
        self.transform = Compose([Resize((512, 512), antialias=True), ToTensor(),
                                  Normalize((0.5,) * 3, (0.5,) * 3)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def batches(dataset, size, seed=None):
    order = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=size, shuffle=order is not None, generator=order)


def json_file(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def rng(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


@torch.no_grad()
def generate(net, count, seed, batch_size, profile):
    noise = rng(seed)
    for offset in range(0, count, batch_size):
        n = min(batch_size, count - offset)
        z = profile.noise * torch.randn((n, 3, 512, 512), device="cuda", generator=noise)
        t = z.new_ones(n)
        y = torch.full((n,), 821, device=z.device, dtype=torch.long)
        u, _ = net(z, t, t, profile.omega * t, profile.guidance_min * t, profile.guidance_max * t, y)
        yield z - u  # Official one-step solver, t=1, r=0.
        generated = offset + n
        if generated % 100 == 0 or generated == count:
            print(f"  Geração {generated}/{count}", flush=True)


@contextmanager
def use_ema(parameters, ema):
    with torch.no_grad():
        online = [p.detach().clone() for p in parameters]
        for p, avg in zip(parameters, ema):
            p.copy_(avg)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, value in zip(parameters, online):
                p.copy_(value)


def epoch(net, loader, objective, seed, parameters, ema, optimizer=None):
    net.train(optimizer is not None)
    noise = rng(seed)
    sums = torch.zeros(4, device="cuda")
    seen = 0
    stage = "Treino" if optimizer is not None else "Validação"
    print(f"  {stage} 0/{len(loader.dataset)} imagens", flush=True)
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    for step, images in enumerate(loader):
        x = images.cuda()
        offset = seen % 16
        group_size = min(16, len(loader.dataset) - (seen - offset))
        if offset == 0:
            # Upstream samples a dropout count and applies it to the first rows.
            dropout_count = (torch.rand(group_size, device=x.device, generator=noise) < 0.1).sum()
        positions = torch.arange(offset, offset + len(x), device=x.device)
        diagonal = positions < group_size // 2
        with torch.set_grad_enabled(optimizer is not None):
            loss, parts = objective(x, noise, diagonal, positions < dropout_count, seed + step)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite MeanFlow loss at batch {step + 1}")
        sums += torch.cat((loss.detach().view(1), parts.detach())) * len(x)
        seen += len(x)
        if optimizer:
            (loss * (len(x) / group_size)).backward()
            if seen % 16 == 0 or seen == len(loader.dataset):
                torch.nn.utils.clip_grad_norm_(parameters, float("inf"), error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    torch._foreach_lerp_(ema, parameters, 0.001)
        if seen // 25 != (seen - len(x)) // 25 or seen == len(loader.dataset):
            print(f"  {stage} {seen}/{len(loader.dataset)} imagens | loss {float(sums[0] / seen):.5f}",
                  flush=True)
    return dict(zip(("loss", "mse_u", "mse_v", "perceptual"), (sums / seen).tolist()))


def probe(net, x):
    t = x.new_full((len(x),), 0.7)
    r = t.new_full(t.shape, 0.25)
    labels = torch.full(t.shape, 821, device=x.device, dtype=torch.long)

    def evaluate(state, time):
        return net(state, time, time - r, 4 * t, 0.2 * t, 0.6 * t, labels)

    return evaluate, t


def preflight(net, x, adapters, objective, baseline):
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    evaluate, t = probe(net, x)
    params = list(adapters.values())
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    with torch.no_grad():
        outputs = evaluate(x, t)
        for received, expected in zip(outputs, baseline):
            torch.testing.assert_close(received, expected, rtol=0, atol=0)
    # Exercise a full effective batch, plus AdamW state and adapter EMA allocation.
    ema = [p.detach().clone() for p in params]
    gradients = []
    for offset in range(0, 16, len(x)):
        mask = torch.arange(offset, offset + len(x), device=x.device) < 8
        dropped = torch.arange(offset, offset + len(x), device=x.device) < 2
        loss, parts = objective(x, rng(42 + offset), mask, dropped, 42 + offset)
        if not torch.isfinite(loss) or not torch.isfinite(parts).all():
            raise FloatingPointError("Nonfinite preflight loss")
        (loss * (len(x) / 16)).backward()
    for name, param in net.named_parameters():
        if param.requires_grad:
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise FloatingPointError(f"Missing or nonfinite adapter gradient: {name}")
            if name.endswith(".b"):
                gradients.append(param.grad.norm())
        elif param.grad is not None:
            raise RuntimeError(f"Frozen parameter has a gradient: {name}")
    if not torch.stack(gradients).any():
        raise RuntimeError("All LoRA B gradients are zero")
    optimizer.step()
    with torch.no_grad():
        torch._foreach_lerp_(ema, params, 0.001)
        v = torch.randn(x.shape, device=x.device, generator=rng(123))
        dt = torch.ones_like(t)
        _, tangent = torch.func.jvp(evaluate, (x, t), (v, dt))
        eps = 1e-3
        upper, lower = evaluate(x + eps * v, t + eps * dt), evaluate(x - eps * v, t - eps * dt)
        errors = []
        for exact, plus, minus in zip(tangent, upper, lower):
            approx = (plus - minus) / (2 * eps)
            relative = ((exact - approx).norm() / approx.norm().clamp_min(1e-8)).item()
            if not 0 <= relative < 0.05:
                raise RuntimeError(f"JVP central-difference relative error: {relative}")
            errors.append(relative)
    torch.cuda.synchronize()
    return {"initial_max_abs": 0.0, "jvp_relative_error_u_v": errors,
            "preflight_seconds": perf_counter() - started,
            "gradient_norm_max_b": float(torch.stack(gradients).max()),
            "trainable_parameters": sum(p.numel() for p in params),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


class MetricImages(Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index]


@torch.no_grad()
def dinov2_features(model, images):
    from torchvision.transforms.functional import normalize, resize
    features = []
    for batch in images.split(8):
        batch = resize(batch.cuda().float() / 255, [224, 224], antialias=True)
        batch = normalize(batch, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        features.append(model(pixel_values=batch).last_hidden_state[:, 0].cpu())
    return torch.cat(features)


def metrics(real, fake):
    from torch_fidelity import calculate_metrics
    from transformers import AutoModel

    print("  Métricas: FID, IS e KID", flush=True)
    scores = calculate_metrics(input1=MetricImages(fake), input2=MetricImages(real), cuda=True,
                               isc=True, fid=True, kid=True, kid_subset_size=min(100, len(real)),
                               batch_size=8, rng_seed=42, verbose=False)
    print("  Métricas: FD-DINOv2", flush=True)
    encoder = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
    scores["fd_dinov2"] = frechet(dinov2_features(encoder, real), dinov2_features(encoder, fake))
    return {k: float(v) for k, v in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("torch-repo", "checkpoint", "dataset", "output"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--jax-repo", type=lambda path: Path(path).resolve())
    backend.add_argument("--torch-training-repo", type=lambda path: Path(path).resolve())
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--variant", choices=PROFILES, default="L/32")
    parser.add_argument("--allow-other-gpu", action="store_true",
                        help="Permit preflight and training on a CUDA GPU other than the RTX A6000.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    profile = PROFILES[args.variant]

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime.")
    if "RTX A6000" not in torch.cuda.get_device_name() and not args.allow_other_gpu:
        raise RuntimeError("Select an RTX A6000 or explicitly pass --allow-other-gpu.")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.dataset)
    train = RF100RGB(args.dataset, manifest["train"])
    valid = RF100RGB(args.dataset, manifest["valid"])
    signature = {
        "checkpoint": str(args.checkpoint),
        "variant": args.variant,
        "dataset_sha256": hashlib.sha256(json.dumps(manifest).encode()).hexdigest(),
        "microbatch": args.microbatch, "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()
                                      + Path(pmf_official.__file__).read_bytes()).hexdigest(),
    }
    repo_names = ("torch", "torch_training") if args.torch_training_repo else ("torch", "jax")
    for name in repo_names:
        signature[f"{name}_revision"] = subprocess.check_output(
            ["git", "-C", str(getattr(args, f"{name}_repo")), "rev-parse", "HEAD"], text=True,
        ).strip()
    if args.torch_training_repo:
        if signature["torch_training_revision"] != pmf_torch_backend.REVISION:
            raise ValueError(f"Expected third-party revision {pmf_torch_backend.REVISION}.")
        signature["torch_backend_sha256"] = hashlib.sha256(
            Path(pmf_torch_backend.__file__).read_bytes()).hexdigest()
    marker = args.output / "preflight.json"
    if args.train and (not marker.is_file() or json.loads(marker.read_text())["protocol"] != signature):
        raise RuntimeError("Run --preflight with the same dataset, checkpoint, repos, GPU and microbatch.")
    if args.preflight:
        marker.unlink(missing_ok=True)

    torch.manual_seed(42)
    net = load_model(args.torch_repo, args.checkpoint, profile).cuda()
    if args.torch_training_repo:
        objective = pmf_torch_backend.load_objective(args.torch_training_repo, net, profile)
    else:
        perceptual = load_perceptual(args.jax_repo, profile)

        def objective(x, noise, diagonal, dropped, seed):
            return meanflow_loss(net, x, perceptual, noise, diagonal, dropped, seed, profile)
    if args.preflight:
        x = next(iter(batches(train, args.microbatch))).cuda()
        evaluate, t = probe(net, x)
        with torch.no_grad():
            baseline = evaluate(x, t)
        report = preflight(net, x, add_lora(net), objective, baseline)
        json_file(marker, {"protocol": signature, **report})
        print(json.dumps(report, indent=2), flush=True)
        return

    adapters = add_lora(net)
    params = list(adapters.values())
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    ema = [p.detach().clone() for p in params]
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved_protocol = state["protocol"]
        # Microbatch changes only how the effective batch of 16 is split.
        compatible = signature | {"microbatch": saved_protocol["microbatch"]}
        if (saved_protocol["code_sha256"] not in (signature["code_sha256"], *PREVIOUS_CODE_SHA256)
                or saved_protocol != compatible | {"code_sha256": saved_protocol["code_sha256"]}
                or tuple(state["online"]) != tuple(adapters)
                or tuple(state["ema"]) != tuple(adapters)):
            raise ValueError("Checkpoint protocol or adapter names do not match.")
        with torch.no_grad():
            for (name, p), avg in zip(adapters.items(), ema):
                p.copy_(state["online"][name])
                avg.copy_(state["ema"][name])
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"] + 1
        if saved_protocol["microbatch"] != args.microbatch:
            print(f"Retoma com microbatch {saved_protocol['microbatch']} → {args.microbatch} "
                  "(batch efetivo 16)", flush=True)
    elif (args.output / "epoch_000.pt").exists():
        raise FileExistsError("Use --resume or select a new output directory.")

    real = torch.cat([pixels(x) for x in batches(valid, 8)])
    for number in range(start, 51):
        begin = perf_counter()
        print(f"Época {number}/50", flush=True)
        report = {"epoch": number}
        if number:
            report["train"] = epoch(net, batches(train, args.microbatch, 42 + number), objective,
                                    10000 * number, params, ema, optimizer)
        report["train_seconds"] = perf_counter() - begin if number else 0.0
        with use_ema(params, ema):
            report["valid"] = epoch(net, batches(valid, args.microbatch), objective, 123, params, ema)
        target = args.output / f"epoch_{number:03d}"
        print(json.dumps(report), flush=True)
        if number % 5 == 0:
            with use_ema(params, ema):
                net.eval()
                count = 1000 if number % 10 == 0 else 16
                print(f"  Geração 0/{count}", flush=True)
                fake = torch.cat([pixels(x).cpu() for x in generate(net, count, 456, 2, profile)])
            save_image(fake[:16].float() / 255, target.with_suffix(".png"), nrow=4)
            if number % 10 == 0:
                report.update(metrics=metrics(real, fake), generated=count, real=len(real))
                print(json.dumps(report["metrics"]), flush=True)
        json_file(target.with_suffix(".json"), report)
        temporary = target.with_suffix(".tmp")
        torch.save({"epoch": number, "protocol": signature, "optimizer": optimizer.state_dict(),
                    "online": {k: p.detach().cpu() for k, p in adapters.items()},
                    "ema": {k: p.detach().cpu() for k, p in zip(adapters, ema)}}, temporary)
        temporary.replace(target.with_suffix(".pt"))


if __name__ == "__main__":
    main()
