"""Reward terms from Section 5.3, independently testable without a VLM."""

import math

import torch
import torch.nn.functional as F


def rollout_schedule(size, epochs, batch_size, accumulation, objective):
    """Number of loader batches per update. Keep each epoch's tail in paper mode."""
    if objective == "legacy":
        return [accumulation] * (size * epochs // batch_size)
    full_steps, tail = divmod(size, batch_size)
    epoch = [accumulation] * full_steps
    if tail:
        epoch.append(math.ceil(tail / (batch_size // accumulation)))
    return epoch * epochs


def classification_reward(logits, labels, objective):
    """Negative cross-entropy, with optional released batch normalization."""
    score = -F.cross_entropy(logits.float(), labels, reduction="none")
    if objective == "paper":
        return score
    if objective != "legacy":
        raise ValueError(f"Unknown PPO objective: {objective}")
    low, high = score.min(), score.max()
    # A constant batch has no relative preference. Avoid 0/0 for singleton batches.
    return (score - low) / (high - low).clamp_min(torch.finfo(score.dtype).tiny)


def shape_token_rewards(
    rewards, logprobs, ref_logprobs, length_bonus, response_mask, *,
    objective, kl_approximator, kl_coef, length_bonus_score,
):
    """Apply the KL penalty per token and the response reward once per sequence."""
    if kl_approximator == "k1":
        # A sampled log-ratio can be negative even though its expectation is KL.
        kl = logprobs - ref_logprobs
        if objective == "legacy":
            kl = kl.clamp_min(0)
    elif kl_approximator == "k3":
        log_r = ref_logprobs - logprobs
        kl = torch.exp(log_r) - 1.0 - log_r
    else:
        raise ValueError(f"Unknown KL approximator: {kl_approximator}")

    kl = kl.masked_fill(~response_mask, 0)
    non_score_rewards = -kl_coef * kl
    shaped = non_score_rewards.clone()
    score = rewards + length_bonus * length_bonus_score
    if objective == "paper":
        # Generated responses are right-padded. Attach R(x,y) to the last action.
        positions = torch.arange(shaped.size(1), device=shaped.device)
        terminal = positions.expand_as(shaped).masked_fill(~response_mask, -1).amax(dim=1)
        if (terminal < 0).any():
            raise ValueError("PPO received an empty response")
        shaped.scatter_add_(1, terminal[:, None], score[:, None].to(shaped.dtype))
    elif objective == "legacy":
        shaped[:, -1] += score
    else:
        raise ValueError(f"Unknown PPO objective: {objective}")
    return dict(shaped_rewards=shaped, non_score_rewards=non_score_rewards, kl=kl)
