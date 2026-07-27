# FlowRL

FlowRL is a straggler-aware rollout runtime project for code-agent reinforcement
learning. The immediate goal is narrower: establish a real, reproducible,
synchronous GRPO baseline before introducing any new scheduling behavior.

This repository currently contains the Phase 1 initial scaffold. It does not
contain a completed training integration and does not make throughput, latency,
reward, or convergence claims.

## Phase 1 baseline contract

The intended baseline is fixed as follows:

| Item | Phase 1 value |
| --- | --- |
| Model | Qwen2.5-Coder-7B-Instruct |
| Dataset | MBPP |
| Interaction | Single-turn code generation |
| Reward | Unit-test result |
| Algorithm | GRPO |
| Group size | `G=8` (`rollout.n=8`) |
| Hardware | One node with 8x NVIDIA A100-SXM4-80GB |
| Trainer | FSDP on GPU 0-3 |
| Rollout | Four one-GPU vLLM replicas on GPU 4-7 |
| Planned baseline run | 100 consecutive training steps |

The 100-step run has not been completed. The reward integration also remains
pending. Model-generated code is untrusted and must eventually execute in an
isolated sandbox. This repository does not implement that sandbox, so it must
not be used to execute generated code or MBPP tests directly.

## Project phases

1. Phase 1: lock the environment, verify the veRL API at the pinned commit,
   connect the synchronous GRPO baseline, add an isolated unit-test reward
   path, and complete the 100-step run.
2. Later phases: measure the baseline and only then design and evaluate
   straggler-aware rollout scheduling.

FIFO, round-robin, least-loaded, group-aware scheduling, token-budget batching,
backpressure, prediction models, Grafana, WAL, fault recovery, and multi-turn
agents are intentionally outside the current scaffold.

## Synchronous training boundary

The baseline must reuse
`verl.experimental.separation.ray_trainer.SeparateRayPPOTrainer` and its
synchronous `fit()` / `fit_step()` flow:

```text
rollout -> reward -> old log prob -> GRPO advantage -> actor update
        -> checkpoint_manager.update_weights()
```

`verl.experimental.one_step_off_policy.OneStepOffRayTrainer` exposes useful
separated-resource, LLM-server, reward-loop, and initial weight-sync concepts,
but its one-step off-policy training loop is not valid for this baseline. Its
asynchronous `fit`, `fit_step`, and generation loop must not be used here. The
GRPO definition and sample distribution must remain unchanged.

The current adapter deliberately makes no veRL calls. All veRL integration
points must first be checked inside the pinned remote container against commit
`7aed6b230776f963fa09509c10d9c3a767d1102c`.

## Locked environment

- Image:
  `10.200.99.202:15080/001982/verl_z2120:0.8.0-torch2.10-vllm0.18.1-moe-py310`
- Python: 3.10
- veRL: 0.8.0, tag `v0.8.0`, commit
  `7aed6b230776f963fa09509c10d9c3a767d1102c`
- vLLM: 0.18.1
- PyTorch: 2.10.0+cu129
- Required container environment: `NVIDIA_DISABLE_REQUIRE=true`
- FlowRL mount and working tree: `/flowrl/src/flowrl`
- Read-only veRL source: `/workspace/verl-latest/verl`

The image and A100 combination has already passed a BF16 CUDA kernel test.
See [docs/environment.md](docs/environment.md) for the compatibility rationale
and the rules for preserving the environment.

## Long-lived container

On the remote host, start the long-lived container with explicit model and data
mounts. Replace only the two host-side storage paths:

```bash
export FLOWRL_IMAGE=10.200.99.202:15080/001982/verl_z2120:0.8.0-torch2.10-vllm0.18.1-moe-py310

docker run -d \
  --name flowrl-phase1 \
  --gpus all \
  --ipc=host \
  --shm-size=64g \
  -e NVIDIA_DISABLE_REQUIRE=true \
  -v /flowrl/src/flowrl:/flowrl/src/flowrl \
  -v /host/path/to/qwen:/models/qwen:ro \
  -v /host/path/to/mbpp:/datasets/mbpp:ro \
  -w /flowrl/src/flowrl \
  "$FLOWRL_IMAGE" sleep infinity
```

Enter the existing container instead of recreating it for each command:

```bash
docker exec -it flowrl-phase1 bash
```

Inside the container, configure local paths explicitly. The launcher never
downloads a model or dataset:

```bash
export FLOWRL_MODEL_PATH=/models/qwen
export FLOWRL_MBPP_PATH=/datasets/mbpp
python -m flowrl.runtime.main_sync_grpo --validate-only
```

Without `--validate-only`, the current launcher stops at the unimplemented,
remote-verification boundary. That behavior is intentional until the pinned
veRL constructor, config, resource-pool, server, reward, and weight-sync APIs
have been inspected in the remote source tree.

## Repository layout

```text
flowrl/
  configs/                       Phase 1 topology and workload intent
  runtime/                       Pure-Python checks and launch boundary
docs/environment.md              Pinned remote runtime record
tests/test_imports.py            Dependency-free import smoke tests
pyproject.toml                   Python package metadata and CLI entry point
```

Run the local smoke test without CUDA, veRL, vLLM, or network access:

```bash
python -m unittest discover -s tests -v
```
