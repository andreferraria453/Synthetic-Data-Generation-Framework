"""Adapt the third-party Torch objective to RF100 and effective-batch masks."""

import importlib
from types import SimpleNamespace

import torch

from .pmf_official import upstream_imports


REVISION = "624ef8610ba8869443da85147e9094bdd8394dd8"


def load_objective(root, net, profile):
    with upstream_imports(root, "pmf"):
        upstream = importlib.import_module("pmf").pixelMeanFlow
        aux = importlib.import_module("utils.auxloss_util")
        convnext = importlib.import_module("models.convnext")

        class EffectiveBatchMeanFlow(upstream):
            def sample_tr(self, batch_size, device):
                t = self.logit_normal_dist(batch_size, device)
                r = self.logit_normal_dist(batch_size, device)
                mask = self.diagonal[:, None, None, None]
                r = torch.where(mask, t, r)
                self.timestep = torch.maximum(t, r)
                return self.timestep, torch.minimum(t, r), mask

            def cond_drop(self, v_t, v_g, labels):
                return (torch.where(self.dropped, self.num_classes, labels),
                        torch.where(self.dropped[:, None, None, None], v_t, v_g))

            @torch.no_grad()
            def guidance_fn(self, *args):
                return super().guidance_fn(*args)

        # The official full checkpoint has already supplied the actual network.
        with torch.device("meta"):
            objective = EffectiveBatchMeanFlow(
                model_str=profile.model, P_mean=profile.p_mean, P_std=0.8,
                noise_scale=profile.noise, lpips=True, lpips_lambda=0.4,
                convnext=True, convnext_lambda=0.1, perceptual_max_t=profile.perceptual_max_t,
            )
        objective.net = net

        device = next(net.parameters()).device
        features = convnext.load_convnext_model(device)
        # Upstream wraps the frozen extractor in no_grad, which also cuts the
        # gradient to the generated image. Invoke the frozen timm model directly.
        features.forward = features.model.forward
        config = SimpleNamespace(model=SimpleNamespace(lpips=True, convnext=True))
        perceptual = aux.init_auxloss(config, device)

    def loss(x, noise, diagonal, dropped, seed):
        objective.diagonal = diagonal
        objective.dropped = dropped
        labels = torch.full((len(x),), 821, device=x.device, dtype=torch.long)
        rng_seed = int(torch.randint(2**31, (), device=x.device, generator=noise).item())
        aux_value = x.new_zeros(())
        with torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
            torch.random.default_generator.manual_seed(seed)
            if x.is_cuda:
                torch.cuda.manual_seed(rng_seed)

            def masked_aux(pred, target):
                nonlocal aux_value
                mask = objective.timestep.flatten() < profile.perceptual_max_t
                if not mask.any().item():
                    return pred.new_zeros(len(pred)), pred.new_zeros(len(pred))
                terms = perceptual(pred, target)
                if pred.requires_grad and not all(term.requires_grad for term in terms):
                    raise RuntimeError("A third-party perceptual term lost its image gradient.")
                lpips, conv = (term.detach() for term in terms)
                aux_value = ((0.4 * lpips / (lpips + 0.01)
                              + 0.1 * conv / (conv + 0.01)) * mask).mean()
                return terms

            total, parts = objective(x, labels, aux_fn=masked_aux)
        return total, torch.stack((parts["loss_u"], parts["loss_v"], aux_value))

    return loss
