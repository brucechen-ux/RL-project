# Phase 1 Environment Lock

This document records the already validated remote execution environment for
the FlowRL synchronous GRPO baseline. The project must use the long-lived
container and must not install or upgrade the host CUDA toolkit or NVIDIA
driver.

## Hardware

- One node
- 8x NVIDIA A100-SXM4-80GB
- NVSwitch/NVLink interconnect
- GPU 0-3 reserved for the FSDP trainer
- GPU 4-7 reserved for four one-GPU vLLM rollout replicas

## Pinned container runtime

| Component | Locked value |
| --- | --- |
| Image | `10.200.99.202:15080/001982/verl_z2120:0.8.0-torch2.10-vllm0.18.1-moe-py310` |
| Python | 3.10 |
| veRL | 0.8.0 |
| veRL tag | `v0.8.0` |
| veRL commit | `7aed6b230776f963fa09509c10d9c3a767d1102c` |
| vLLM | 0.18.1 |
| PyTorch | 2.10.0+cu129 |
| Required environment | `NVIDIA_DISABLE_REQUIRE=true` |
| FlowRL path | `/flowrl/src/flowrl` |
| veRL source path | `/workspace/verl-latest/verl` (read-only) |

The veRL source tree is evidence for API verification only. Do not patch it,
install into it, or write generated files into it. Any compatibility code must
live in FlowRL's thin adapter.

## NVIDIA compatibility rule

`NVIDIA_DISABLE_REQUIRE=true` is required for this image on the validated A100
host. It bypasses the NVIDIA container image requirement gate; it does not
disable CUDA and it is not evidence by itself that an arbitrary binary stack is
compatible.

The CUDA version declared by a Docker image and the CUDA version printed by the
host's `nvidia-smi` do not need to be numerically identical. They describe
different parts of the stack: the container supplies CUDA user-space
components, while `nvidia-smi` reports driver-side capability. Compatibility
must be decided from the actual driver/container combination and a real CUDA
workload, not from string equality alone.

For this exact image, driver, hardware, and environment-variable combination,
a BF16 CUDA kernel has already run successfully on the A100. That validation is
the basis for the current lock. It does not authorize changing the image,
driver, CUDA libraries, PyTorch, vLLM, or GPU model without repeating the
runtime test.

## Container lifecycle

Use one long-lived container. Start and enter it with the commands documented
in the repository README. Preserve these conditions:

- Pass all eight GPUs to the container.
- Set `NVIDIA_DISABLE_REQUIRE=true` at container creation time.
- Mount FlowRL at `/flowrl/src/flowrl`.
- Keep `/workspace/verl-latest/verl` read-only.
- Mount model and MBPP artifacts from explicit local paths.
- Do not download large artifacts from the launcher.
- Do not modify the host CUDA toolkit or NVIDIA driver.

## Remote checks still required

Before connecting the launcher to veRL, inspect the pinned source and record:

1. The constructor and required collaborators for
   `verl.experimental.separation.ray_trainer.SeparateRayPPOTrainer`.
2. The exact `fit()` and `fit_step()` signatures and their synchronous control
   flow at the pinned commit.
3. The resource-pool and Ray placement APIs that can enforce trainer GPU 0-3
   and rollout GPU 4-7 without changing the synchronous sample flow.
4. The supported way to create four one-GPU vLLM servers and connect them to
   `SeparateRayPPOTrainer`.
5. Reward-loop and reward-manager interfaces for a single-turn unit-test
   reward, including the future isolated-sandbox boundary.
6. The old-log-probability, GRPO advantage, actor-update, checkpoint-manager,
   and `update_weights()` interfaces used by the synchronous path.
7. The authoritative veRL configuration keys corresponding to every value in
   `flowrl/configs/phase1_mbpp_sync_4x4.yaml`.
8. How the installed veRL distribution version and the read-only source tree
   prove tag `v0.8.0` and commit
   `7aed6b230776f963fa09509c10d9c3a767d1102c`.

The `OneStepOffRayTrainer` asynchronous training and generation loops are not a
fallback. They must not be used for the synchronous baseline.

## MBPP format checks still required

Do not assume that a generic MBPP download already matches veRL's input
contract. Inspect the mounted Phase 1 artifact and the pinned veRL data path,
then record:

1. The artifact container and encoding actually used by the remote baseline.
2. The exact schema and data types for task identity, problem text, starter or
   reference code when present, test setup, and unit-test content.
3. The available split names and the selected training split, including record
   count, ordering, filtering, and duplicate handling.
4. The veRL dataset-loader fields and the deterministic mapping from one MBPP
   record to one single-turn Qwen chat prompt.
5. Tokenization, chat-template, maximum-length, truncation, and invalid-record
   behavior.
6. The representation delivered to the reward component and the exact pass,
   fail, timeout, syntax-error, and infrastructure-error reward semantics.
7. That each source prompt produces exactly eight GRPO samples without
   changing the dataset distribution or the GRPO mathematical definition.

Unit-test execution must remain disabled until an isolated sandbox boundary is
available and reviewed. Format verification alone does not make direct code
execution safe.
