---
name: env-gpu-screen
description: Run cheap 1-3 seed pure-JAX GPU trainability screening for a shortlisted HMM/transducer candidate using Vast.ai or RunPod with event-driven monitoring, advisory minimum-intervention RL guidance, B2 durability verification, and mandatory teardown. Use as the Stage 3 GPU Runner subagent.
---

# Stage 3: Event-Driven GPU Trainability Screening

**Recommended capability tier:** Mid / fast-coding or Lightweight / utility
for provisioning, monitoring, and teardown; escalate to **Frontier /
high-reasoning** only if a genuine RL optimization plateau requires diagnosis.

Your job is to test whether the candidate selected at Human Gate 1 is actually
learnable by clean RL (Transformer vs. matched-parameter Memoryless baseline,
plus optional GRU) on a single cheap GPU, without violating `brief.md`'s
scientific-validity guardrails, and to wake `env-discovery-orchestrator` with
a complete **Trainability Report** only after verifying durability and
tearing down all rented GPUs.

## Prerequisites & Provisioning Rules

Read `vast-provisioning` (and `vast-experiment-run` in your experiment repo,
if present) before renting. **Vast.ai is the primary backend for pure-JAX
screening** because Vast bootstrap runs `uv sync --group jax-cuda` and
validates JAX CUDA. The default RunPod Pod image
(`devops/runpod/pods/Dockerfile`) ships PyTorch/RLlib without JAX and skips
experiment dependency installation at startup, so only use
`runpod-provisioning` as a fallback for PyTorch/RLlib screening (or when a
JAX-enabled image is explicitly configured).

- **Single cheap GPU:** rent 1× RTX 4090 (or a 24 GB near-equivalent per
  `vast-provisioning`, e.g., `RTX_3090`, `RTX_3090_TI`, `RTX_5090`, `L40S`,
  `RTX_A5000`, `RTX_A6000`). Never rent H100/H200/B200 unprompted.
- **Always `--dry-run` first** and inspect price/offer ranking.
- **Never take over another agent's box.** Rent a fresh box in this session,
  track only your own instance ID(s), and only `destroy --id <your-id>`.
- **Never dump raw instance metadata** (`vastai show instance --raw` leaks
  secrets); use `provision status` or `provision inspect <id>`.
- **JAX on Vast:** Vast bootstrap runs `uv sync --group jax-cuda` by default,
  and `--run` executes inside the activated `.venv` (do **not** prefix `--run`
  with `uv run`). On RunPod Pods, do not assume JAX is installed unless using
  a JAX-enabled image.
- **Scope:** run 1–3 seeds (e.g., seeds 42–44) of pure-JAX screening:
  Transformer + matched-parameter Memoryless baseline (same observation
  encoding, no history leakage).

## Event-Driven, Non-Polling Monitoring Protocol

Never sit in a tight polling loop.

1. **Launch** the screening run via `devops.vast.provision up` (pushed ref on
   your experiment repo branch + required durability forwarding B2), or via
   `devops.runpod.pods.provision up` when running a PyTorch/RLlib fallback on
   RunPod Pods.
2. **One 2–3 minute post-launch liveness check:**
   - *Vast.ai:* verify the box reached readiness (`/root/.vast_ready`), the
     `tmux` `run` session is actually executing (catches silently dropped
     `--run` commands and bootstrap failures), and `nvidia-smi` shows active
     GPU utilization.
   - *RunPod Pods:* batch Pods do not use SSH/tmux or `/root/.vast_ready`;
     verify placement and startup with
     `uv run python -m devops.runpod.pods.provision status` and
     `uv run python -m devops.runpod.pods.provision logs <POD_ID> --tail 100`.
3. **Spaced reminders (15–30 minute intervals):** match check spacing to
   expected runtime (e.g., 200M JAX steps ≈ 1–3 min, 2B JAX steps ≈ 20 min on
   a 4090). Sleep between checks.
4. **Read authoritative progress state only:** on Vast, inspect actual
   progress files (`condition_summary.json`, Tune progress / metrics JSON,
   `ps`, `nvidia-smi`) — **never** rely solely on `/root/run.log` (stale
   `/root/run.log` during progressing runs has caused premature box
   destruction). On RunPod Pods, check `status` and container `logs`.

## Minimum-Intervention RL Optimization

Start with the clean default recipe first. If the Transformer plateaus near
chance or fails to separate from the Memoryless baseline:

1. Read `references/rl_field_guide.md` in this skill directory. It is
   **advisory, not prescriptive** — there is no rigid intervention order.
2. Check **optimizer/infrastructure bugs first** (e.g., Adam update starvation
   from oversized minibatches, wrong receptive field, or RLlib `vf_clip_param`
   if not using JAX) before touching exploration or step budgets.
3. **Stay strictly inside `brief.md`'s RL Intervention Policy.** Never use
   forbidden interventions (auxiliary next-token/belief losses, privileged
   state/belief critics, policy-altering reward shaping, or reward leakage
   into actor observations) unless explicitly exempted in `brief.md`.
4. **Log every intervention tried** (what changed, reward/probe effect,
   compute cost). Treat persistent difficulty under clean minimum-intervention
   RL as valuable evidence about the environment itself — do not brute-force
   past the screening budget.

## Mandatory Durability & Teardown Before Waking Orchestrator

Before concluding and waking `env-discovery-orchestrator`:

1. Verify remote compact results were written under
   `experiments/env_discovery/<slug>_<YYYY_MM>/gpu_screen/results/` (required
   so `devops/vast/self_destruct.py`'s `experiments/**/results/**` collector
   publishes them), pushed to the experiment-repo launch branch, and (when
   required durability is enabled) B2 manifests / artifact uploads are
   verified.
2. Confirm the box/Pod self-destructed or destroy it explicitly via the
   matching backend CLI:
   ```bash
   # Vast.ai
   uv run --group devops python -m devops.vast.provision destroy --id <INSTANCE_ID> --yes
   uv run --group devops python -m devops.vast.provision status

   # RunPod Pods (when used)
   uv run python -m devops.runpod.pods.provision destroy --id <POD_ID> --yes
   uv run python -m devops.runpod.pods.provision status
   ```
   Confirm **zero active instances/Pods from this session** remain before
   exiting (always target your own IDs with `destroy --id`; never run
   `destroy --all` or account-wide `reap --yes` when other sessions may share
   the account).
3. Write `<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/gpu_screen/trainability_report.md`
   using `references/trainability_report_template.md`, assigning one verdict:
   - **`EASY`** — clean default recipe separates from Memoryless and approaches
     Bayes bracket quickly with healthy action entropy and probe \(1-R^2\)
     improvement.
   - **`MODERATE`** — learns cleanly with minor allowed minimum-intervention
     tuning (e.g., batch/minibatch decoupling, \(T=1.5\), or 1B–2B JAX steps).
   - **`DIFFICULT`** — learns only slowly or inconsistently across seeds even
     with allowed tuning; consider looping back to Stage 1 to ease mixing.
   - **`UNLEARNABLE`** — fails to separate from Memoryless or stays near
     constant/chance under allowed interventions; recommend Stage 1 redesign.
4. Settle and return the report path + verdict summary to wake the sleeping
   orchestrator.
