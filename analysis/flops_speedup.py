"""LLM-FLOPs speedup with VLA-ADP's complexity model (their Eqs. 19-24), for Table 12.

Prompt token counts (with BOS) measured with the OpenVLA-OFT tokenizer on the LIBERO
instructions: Spatial 32.1, Object 25.4, Goal 23.4. Pruned-call shares: Table 1 (capped).
"""
D, M, H, NH, HD = 4096, 11008, 32, 32, 128            # LLaMA-2 7B
F = lambda S: H * (2 * S * S * D + 4 * S * D * D + 6 * S * D * M)
seq = lambda k, txt: 1 + k + 1 + txt + 56 + 1          # Eq. 21: BOS, visual, proprio, text, 8x7 actions, stop
TXT = {"spatial": 31.1, "object": 24.4, "goal": 22.4}  # prompt tokens without BOS
KEEP = 62 + 92                                         # Dual-30 pruned call
score = {"ours": lambda t: 2 * 2.24e6 * 512,           # two per-patch MLPs over 512 patches
         "adp": lambda t: 2 * t * D * D + 2 * 512 * D * D + 2 * NH * t * 512 * HD}  # Eq. 22
for name, gamma in [("ours", 0.421), ("adp", 0.420)]:
    r = [F(seq(512, t)) / ((1 - gamma) * F(seq(512, t)) + gamma * (F(seq(KEEP, t)) + score[name](t)))
         for t in TXT.values()]
    print(name, [round(x, 3) for x in r], "mean", round(sum(r) / len(r), 2))
