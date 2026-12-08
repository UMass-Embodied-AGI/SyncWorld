---
name: Bug Report
about: Report a reproducible bug or unexpected behavior
title: "[BUG] <short description>"
labels: 'bug'
assignees: ''

---

## Bug Description

<!-- Clear and concise description of the bug. What did you expect? What happened? -->

## Reproduction Steps

```bash
# Minimal command or script to reproduce (training, video evaluation or RoboLab evaluation)
```

**Reproducibility:**

- [ ] Always
- [ ] Intermittently (~___% of the time)
- [ ] Only once

## Expected vs. Actual Behavior

|              | Description                 |
| ------------ | --------------------------- |
| **Expected** | What you expected to happen |
| **Actual**   | What actually happened      |

## Outputs

<details>
<summary>Error / Stack Trace</summary>

<!-- Attach or paste error / stack trace -->

</details>

<details>
<summary>Log Files</summary>

<!-- Attach or paste logs from the output directory -->

</details>

## System Information

| Field              | Value                                                                                                        |
| ------------------ | ------------------------------------------------------------------------------------------------------------ |
| **Environment**    | <!-- e.g. conda + uv / NGC container -->                                                                     |
| **Install**        | <!-- e.g. uv sync --frozen --extra train --group=cu130-train -->                                             |
| **Checkpoint**     | <!-- e.g. yyuncong/SyncWorld (download date or commit), or your run's iter_000010000 -->                     |
| **Evaluation set** | <!-- e.g. SyncWorld-Evaluation/evaluation_libero with --camera-views side_rgb, or the RoboLab task / arm --> |
| **Hardware**       | <!-- e.g. DGX H100 x8, single A100 80GB -->                                                                  |
| **OS**             | <!-- e.g. Ubuntu 22.04 / 24.04 -->                                                                           |
| **GPU Driver**     | <!-- e.g. 580.95.05 -->                                                                                      |
| **CUDA Version**   | <!-- e.g. 13.0 (python -c "import torch; print(torch.version.cuda)") -->                                     |
| **Python Version** | <!-- e.g. 3.13.15 -->                                                                                        |
| **Commit**         | <!-- git rev-parse --short HEAD -->                                                                          |

## Additional Context

<!-- Workarounds tried, related issues, etc. -->
