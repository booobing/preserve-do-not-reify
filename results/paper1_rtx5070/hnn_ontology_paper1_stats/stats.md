| factor | metric | control | mean diff [95% CI] | t(4) | p | p (Holm) | sign-flip p | d_z | wins |
|---|---|---|---|---|---|---|---|---|---|
| `v1_baseline` | retrieval.recall@5 | `reified_binary` | +0.186 [+0.129, +0.244] | 9.02 | 0.0008 | 0.0092 | 0.0625 | 4.03 | 5/5 |
| `v1_baseline` | completion.acc@1 | `reified_binary` | +0.059 [+0.040, +0.079] | 8.37 | 0.0011 | 0.0105 | 0.0625 | 3.74 | 5/5 |
| `v2a_inductive` | retrieval.recall@5 | `reified_binary` | +0.149 [+0.084, +0.214] | 6.37 | 0.0031 | 0.0187 | 0.0625 | 2.85 | 5/5 |
| `v2a_inductive` | completion.acc@1 | `reified_binary` | +0.120 [+0.074, +0.166] | 7.25 | 0.0019 | 0.0154 | 0.0625 | 3.24 | 5/5 |
| `v2b_head` | retrieval.recall@5 | `reified_binary` | +0.161 [+0.036, +0.286] | 3.57 | 0.0234 | 0.0702 ✗ | 0.0625 | 1.60 | 5/5 |
| `v2b_head` | completion.acc@1 | `reified_binary` | +0.086 [+0.058, +0.115] | 8.50 | 0.0011 | 0.0105 | 0.0625 | 3.80 | 5/5 |
| `v2c_text` | retrieval.recall@5 | `reified_binary` | +0.234 [+0.028, +0.440] | 3.16 | 0.0342 | 0.0702 ✗ | 0.0625 | 1.41 | 5/5 |
| `v2c_text` | completion.acc@1 | `reified_binary` | +0.149 [+0.114, +0.185] | 11.71 | 0.0003 | 0.0037 | 0.0625 | 5.24 | 5/5 |
| `v2d_real` | completion.mrr | `reified_binary` | +0.029 [+0.022, +0.036] | 11.98 | 0.0003 | 0.0036 | 0.0625 | 5.36 | 5/5 |
| `v2d_real` | completion.acc@10 | `reified_binary` | +0.074 [+0.065, +0.083] | 22.26 | 0.0000 | 0.0003 | 0.0625 | 9.96 | 5/5 |
| `v2_combined` | retrieval.recall@5 | `reified_binary` | +0.232 [+0.079, +0.386] | 4.20 | 0.0137 | 0.0548 ✗ | 0.0625 | 1.88 | 5/5 |
| `v2_combined` | completion.acc@1 | `reified_binary` | +0.064 [-0.006, +0.135] | 2.54 | 0.0641 | 0.0702 ✗ | 0.1250 | 1.14 | 4/5 |
| `v2e_depth_parity` | retrieval.recall@5 | `reified_binary_deep` | +0.243 [+0.117, +0.368] | 5.36 | 0.0058 | 0.0292 | 0.0625 | 2.40 | 5/5 |
| `v2e_depth_parity` | completion.acc@1 | `reified_binary_deep` | +0.120 [+0.073, +0.168] | 7.06 | 0.0021 | 0.0154 | 0.0625 | 3.16 | 5/5 |

Holm-significant at alpha=0.05: 10/14
