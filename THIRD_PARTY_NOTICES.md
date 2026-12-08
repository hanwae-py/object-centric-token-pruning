# Third-party notices

The files under `third_party/` are patches to, and a modified file from, the following projects. They are
distributed under the licenses of those projects.

| Project | Source | License |
|---|---|---|
| OpenVLA-OFT | https://github.com/moojink/openvla-oft | MIT, Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang |
| VLA-ADP | https://github.com/chen7086/VLA-ADP | MIT (inherited from OpenVLA-OFT) and Apache License 2.0 (`LICENSE.txt` in that repository) |
| LIBERO | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT, Copyright (c) 2023 Lifelong Robot Learning |

`pruning/lib/adp_gate.py` is a port of the motion-gate controller (`_OnlineStrategyController`) in VLA-ADP and keeps its license.

The policy checkpoints are not redistributed here. Download them from Hugging Face under their own terms.
