"""
Benchmark GR00T N1.7 inference with dummy data.

Reports (mean ± std, wall-clock with cuda sync):
  - Data processing  (processor + collator, CPU-bound)
  - Backbone         (Qwen3-VL forward)
  - Action head      (DiT flow-matching, num_inference_timesteps NFEs)
  - E2E              (sum of above)

Usage (from Isaac-GR00T/):
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/time_gr00t_inference.py \
      --model_path checkpoints/GR00T-N1.7-3B \
      [--n_runs 20] [--warmup 5] [--device cuda:0]
"""
import argparse
import sys
import time

import numpy as np
import torch

import gr00t.model  # noqa: F401 — registers Gr00tN1d7

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType, VLAStepData
from gr00t.policy.gr00t_policy import Gr00tPolicy


def wall_timer(fn, n_warmup, n_runs, device):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize(device)
    times = []
    for _ in range(n_runs):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times)), float(np.std(times))


def _rec_to_bf16(x):
    if isinstance(x, torch.Tensor) and torch.is_floating_point(x):
        return x.to(dtype=torch.bfloat16)
    elif isinstance(x, dict) or hasattr(x, "items"):
        return {k: _rec_to_bf16(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [_rec_to_bf16(v) for v in x]
    return x


def build_dummy_obs(policy, H=256, W=256):
    """Build a batch=1 dummy observation matching the policy's modality config."""
    cfg = policy.modality_configs

    video_T = len(cfg["video"].delta_indices)
    state_T = len(cfg["state"].delta_indices)
    lang_T  = len(cfg["language"].delta_indices)

    video = {}
    for k in cfg["video"].modality_keys:
        video[k] = np.random.randint(0, 256, (1, video_T, H, W, 3), dtype=np.uint8)

    state = {}
    for k in cfg["state"].modality_keys:
        D = 7  # generic state dim; processor will handle it
        state[k] = np.zeros((1, state_T, D), dtype=np.float32)

    language = {
        policy.language_key: [["pick up the object"] * lang_T]
    }

    return {"video": video, "state": state, "language": language}


def prepare_inputs(policy, obs):
    """Replicate _get_action preprocessing up to collate — same as benchmark_inference.py."""
    batch_size = obs["video"][list(obs["video"].keys())[0]].shape[0]
    processed = []
    for i in range(batch_size):
        single = {
            "video":    {k: v[i] for k, v in obs["video"].items()},
            "state":    {k: v[i] for k, v in obs["state"].items()},
            "language": {k: v[i] for k, v in obs["language"].items()},
        }
        vla = VLAStepData(
            images=single["video"],
            states=single["state"],
            actions={},
            text=single["language"][policy.language_key][0],
            embodiment=policy.embodiment_tag,
        )
        msgs = [{"type": MessageType.EPISODE_STEP.value, "content": vla}]
        processed.append(policy.processor(msgs))
    collated = policy.collate_fn(processed)["inputs"]
    return _rec_to_bf16(collated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="checkpoints/GR00T-N1.7-3B")
    parser.add_argument("--embodiment_tag", default="OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n_runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--res", type=int, default=256, help="Dummy image H=W")
    args = parser.parse_args()

    device = torch.device(args.device)

    print(f"\nLoading GR00T N1.7 from {args.model_path} ...")
    policy = Gr00tPolicy(
        model_path=args.model_path,
        embodiment_tag=EmbodimentTag.resolve(args.embodiment_tag),
        device=device,
        strict=False,
    )
    policy.model.eval()

    denoising_steps = policy.model.action_head.num_inference_timesteps
    action_horizon  = policy.model.action_head.action_horizon
    print(f"Embodiment: {args.embodiment_tag}")
    print(f"Action horizon: {action_horizon}  |  Denoising steps (NFEs): {denoising_steps}")
    print(f"Device: {device}  |  n_runs: {args.n_runs}  |  image res: {args.res}x{args.res}")

    obs = build_dummy_obs(policy, H=args.res, W=args.res)

    # pre-collate once for GPU timing sections
    collated = prepare_inputs(policy, obs)

    print(f"\n{'Component':<35} {'mean_ms':>10} {'std_ms':>8}")
    print("-" * 55)

    # 1. Data processing (CPU-bound, no cuda sync needed but keep consistent)
    def data_fn():
        prepare_inputs(policy, obs)

    m, s = wall_timer(data_fn, n_warmup=10, n_runs=args.n_runs, device=device)
    print(f"  {'Data processing (CPU)':33} {m:10.1f} {s:8.1f}")

    # 2. Backbone (Qwen3-VL)
    def backbone_fn():
        with torch.inference_mode():
            backbone_inputs, action_inputs = policy.model.prepare_input(collated)
            policy.model.backbone(backbone_inputs)

    # run once to get backbone_outputs for action head timing
    with torch.inference_mode():
        backbone_inputs, action_inputs = policy.model.prepare_input(collated)
        backbone_outputs = policy.model.backbone(backbone_inputs)

    m_bb, s_bb = wall_timer(backbone_fn, n_warmup=args.warmup, n_runs=args.n_runs, device=device)
    print(f"  {'Backbone (Qwen3-VL)':33} {m_bb:10.1f} {s_bb:8.1f}")

    # 3. Action head (DiT, full denoising)
    def action_fn():
        with torch.inference_mode():
            policy.model.action_head.get_action(backbone_outputs, action_inputs)

    m_ah, s_ah = wall_timer(action_fn, n_warmup=args.warmup, n_runs=args.n_runs, device=device)
    print(f"  {f'Action head (DiT, {denoising_steps} NFEs)':33} {m_ah:10.1f} {s_ah:8.1f}")

    # 4. E2E
    def e2e_fn():
        with torch.inference_mode():
            policy.model.get_action(**collated)

    m_e2e, s_e2e = wall_timer(e2e_fn, n_warmup=args.warmup, n_runs=args.n_runs, device=device)
    print(f"  {'E2E (backbone + action head)':33} {m_e2e:10.1f} {s_e2e:8.1f}")

    # 5. Decoupled-mode rows (forward_vlm + forward_dit, mirrors DecoupledGr00tPolicy)
    inputs_dict = collated["inputs"]

    def decoupled_miss_fn():
        """Cold-cache scenario: forward_vlm + forward_dit per call."""
        with torch.inference_mode():
            vlm_out = policy.model.forward_vlm(inputs_dict)
            policy.model.forward_dit(vlm_out, inputs_dict)

    def decoupled_hit_fn():
        """Warm-cache scenario: only forward_dit per call, cached vl_embeds reused."""
        with torch.inference_mode():
            policy.model.forward_dit(_cached_vlm, inputs_dict)

    # Pre-cache the VLM output once for the hit measurement
    with torch.inference_mode():
        _cached_vlm = policy.model.forward_vlm(inputs_dict)

    m_dm, s_dm = wall_timer(decoupled_miss_fn, n_warmup=args.warmup, n_runs=args.n_runs, device=device)
    print(f"  {'Decoupled MISS (vlm + dit)':33} {m_dm:10.1f} {s_dm:8.1f}")

    m_dh, s_dh = wall_timer(decoupled_hit_fn, n_warmup=args.warmup, n_runs=args.n_runs, device=device)
    print(f"  {'Decoupled HIT  (dit only)':33} {m_dh:10.1f} {s_dh:8.1f}")

    print()
    print(f"  Unified (sync, current default):   ~{m_e2e + m:.0f} ms / call  →  ~{1000/(m_e2e + m):.1f} Hz")
    print(f"  Decoupled hit (async VLM + DiT):   ~{m_dh:.0f} ms / call         →  ~{1000/m_dh:.1f} Hz")
    print(f"  Frequency uplift (decoupled hit):  ~{(m_e2e + m) / m_dh:.1f}x")
    print()


if __name__ == "__main__":
    main()
