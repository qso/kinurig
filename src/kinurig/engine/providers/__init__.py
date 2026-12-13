"""Resolve all drawing passes through a single configured adapter."""

from .nano_banana3 import NanoBanana3Provider, collect_generation_costs


def provider_for(cfg, receipts):
    return NanoBanana3Provider(cfg.providers.nano_banana3, usage_dir=receipts)


def record_costs(root, state):
    costs = collect_generation_costs(root / "work/generation")
    state.update(
        costs=costs,
        estimated_usd=None if costs else 0,
        unpriced_requests=len(costs),
    )
