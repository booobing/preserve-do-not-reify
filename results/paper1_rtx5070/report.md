# Stored vs. rerun

| comparison | stored verdict | rerun verdict | stored means (seeds 1–5) | rerun means |
|---|---|---|---|---|
| study2 | hyper_wins | hyper_wins | hyper mrr 0.6553 / hits@10 0.7766; reified mrr 0.6485 / hits@10 0.7708 | hyper mrr 0.6541 / hits@10 0.7768; reified mrr 0.6468 / hits@10 0.7711 |
| study3_J1 | native_hyper_wins | native_hyper_wins | native_hyper mrr 0.6648 / hits@10 0.7777; native_reified mrr 0.6561 / hits@10 0.7686 | native_hyper mrr 0.6632 / hits@10 0.7781; native_reified mrr 0.6555 / hits@10 0.7698 |
| study3_J2 | native_hyper_wins | native_hyper_wins | native_hyper mrr 0.6648 / hits@10 0.7777; native_prune mrr 0.6519 / hits@10 0.7709 | native_hyper mrr 0.6632 / hits@10 0.7781; native_prune mrr 0.6522 / hits@10 0.7721 |
| hahe_J3 | hahe_wins | hahe_wins | native_hyper mrr 0.6648 / hits@10 0.7777; hahe mrr 0.6784 / hits@10 0.7947 | native_hyper mrr 0.6632 / hits@10 0.7781; hahe mrr 0.6772 / hits@10 0.7939 |
| jf17k_K1 | — | no_consistent_order | — | hyper mrr 0.3800 / hits@10 0.5823; reified mrr 0.3785 / hits@10 0.5745 |
| jf17k_K2 | — | native_hyper_wins | — | native_hyper mrr 0.3787 / hits@10 0.5775; native_reified mrr 0.3765 / hits@10 0.5727 |
| jf17k_K3 | — | native_hyper_wins | — | native_hyper mrr 0.3787 / hits@10 0.5775; native_prune mrr 0.3745 / hits@10 0.5723 |
| study1_v1_baseline | success | success | hyper retrieval.recall@5 0.8632 / completion.acc@1 0.5017; reified_binary retrieval.recall@5 0.6701 / completion.acc@1 0.4237 | hyper retrieval.recall@5 0.8632 / completion.acc@1 0.5017; reified_binary retrieval.recall@5 0.6769 / completion.acc@1 0.4424 |
| study1_v2a_inductive | success | success | hyper retrieval.recall@5 0.8701 / completion.acc@1 0.3102; reified_binary retrieval.recall@5 0.7231 / completion.acc@1 0.2119 | hyper retrieval.recall@5 0.8701 / completion.acc@1 0.3102; reified_binary retrieval.recall@5 0.7214 / completion.acc@1 0.1898 |
| study1_v2b_head | success | success | hyper retrieval.recall@5 0.8632 / completion.acc@1 0.5017; reified_binary retrieval.recall@5 0.6991 / completion.acc@1 0.4034 | hyper retrieval.recall@5 0.8632 / completion.acc@1 0.5017; reified_binary retrieval.recall@5 0.7026 / completion.acc@1 0.4153 |
| study1_v2c_text | success | success | hyper retrieval.recall@5 0.8462 / completion.acc@1 0.4051; reified_binary retrieval.recall@5 0.5846 / completion.acc@1 0.2508; flat_text retrieval.recall@5 0.8974 / completion.acc@1 0.2356 | hyper retrieval.recall@5 0.8462 / completion.acc@1 0.4051; reified_binary retrieval.recall@5 0.6120 / completion.acc@1 0.2559; flat_text retrieval.recall@5 0.8974 / completion.acc@1 0.2339 |
| study1_v2d_real | success | success | hyper completion.mrr 0.1472 / completion.acc@10 0.2893; reified_binary completion.mrr 0.1181 / completion.acc@10 0.2155 | hyper completion.mrr 0.1472 / completion.acc@10 0.2893; reified_binary completion.mrr 0.1181 / completion.acc@10 0.2155 |
| study1_v2_combined | success | success | hyper retrieval.recall@5 0.8154 / completion.acc@1 0.2339; reified_binary retrieval.recall@5 0.6051 / completion.acc@1 0.1780 | hyper retrieval.recall@5 0.8154 / completion.acc@1 0.2339; reified_binary retrieval.recall@5 0.5829 / completion.acc@1 0.1695 |
| study1_v2e_depth_parity | success | success | hyper retrieval.recall@5 0.8632 / completion.acc@1 0.5017; reified_binary_deep retrieval.recall@5 0.6718 / completion.acc@1 0.4000 | hyper retrieval.recall@5 0.8632 / completion.acc@1 0.5017; reified_binary_deep retrieval.recall@5 0.6205 / completion.acc@1 0.3814 |
