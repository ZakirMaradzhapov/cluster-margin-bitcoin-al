| Section | Claim in the paper | Recomputed | Result |
|---|---|---|---|
| III.C | pool 307,166 = 289,084 of 245 named + 18,082 type-only | (307166, 289084, 245, 18082) | OK |
| III.C | new 5,310, ~20/service | (5310, 21.9) | OK |
| III.C | unseen 904 addresses, 14 services, 2/type, 1 mixer & 1 other | (904, 14, {'darknet': 2, 'exchange': 2, 'gambling': 2, 'mining': 2, 'mixer': 1, 'p2p_service': 2, 'ransomware_scam': 2, 'service_other': 1}) | OK |
| III.C/Table | exchanges 34%, smallest ransomware 4.1% | (0.341, 'ransomware_scam', 0.041) | OK |
| IV.C | pool: 5 mixer, 6 P2P, 8 ransomware services | {'mixer': 5, 'p2p_service': 6, 'ransomware_scam': 8} | OK |
| III.G | budgets 0.08–3.3% | 0.08–3.26 | OK |
| III.G | full macro F1 0.874 | 0.874 | OK |
| IV.A | 250: 0.56–0.59; sequential 0.591 | [('random', 0.557), ('random_strat', 0.568), ('cluster', 0.591), ('kcenter', 0.591), ('entropy', 0.591), ('margin', 0.591), ('cluster_margin', 0.591)] | OK |
| IV.A | 1k: 0.77 vs 0.72 | (0.77, 0.767, 0.721) | OK |
| IV.A | 2k: 0.81–0.82 ≈ random 5k | (0.814, 0.819, 0.812) | OK |
| IV.A | 5k: 0.85–0.86 > random 10k 0.837 | (0.851, 0.858, 0.837) | OK |
| IV.A | 10k 0.868–0.870 = 99%, random 96% | (0.868, 0.87, 99.3, 99.5, 95.7) | OK |
| IV.A | cm−margin mean diff ≤ 0.007; only 5k significant (0.858 vs 0.851, p = 0.005), others p ≥ 0.084; Wilcoxon p = 0.17 | ([0.003, -0.003, 0.005, 0.007, 0.002], [0.725, 0.629, 0.084, 0.005, 0.433], 0.17) | OK |
| IV.A | entropy ≈ K-Means; below random at 10k (0.831 vs 0.837) | [(0.682, 0.691), (0.731, 0.738), (0.777, 0.774), (0.82, 0.811), (0.831, 0.838)] | OK |
| IV.A | K-Means > random only to 1k (+0.039, +0.016), none from 5k | [0.039, 0.016, 0.008, -0.001, 0.002] | OK |
| IV.A | core-set worst everywhere, 0.781 at 10k | ['kcenter', 'kcenter', 'kcenter', 'kcenter', 'kcenter', 0.781] | OK |
| IV.A | 2k core-set 430 mining/68 darknet vs random 100/306 | [[430.0, 68.0], [100.0, 306.0]] | OK |
| IV.C | unseen: full 0.285; 10k margin, cm and random all 0.28 | (0.285, 0.282, 0.281, 0.277) | OK |
| IV.C | unseen 5k: margin 0.277, cm 0.283 vs random 0.263 | (0.277, 0.283, 0.263) | OK |
| IV.C | unseen t-test p ≤ 0.032 at 5k, not significant at 10k | [0.009, 0.032, 0.164, 0.367] | OK |
| IV.C | margin-based about as good as full on unseen | (0.282, 0.281, 0.285) | OK |
| IV.C | unseen darknet & mining F1 0.67–0.72 (margin-based) | [0.71, 0.72, 0.67, 0.67] | OK |
| IV.C | unseen mixer/P2P/ransomware/other F1 ≤ 0.14 | 0.138 | OK |
| IV.B | gains: P2P +0.10, mixer & ransomware +0.07, mining +0.03, random mining 0.90 | ({'darknet': 0.06, 'exchange': 0.03, 'gambling': 0.02, 'mining': 0.03, 'mixer': 0.07, 'p2p_service': 0.1, 'ransomware_scam': 0.07, 'service_other': 0.05}, 0.9) | OK |
| IV.B | P2P hardest for every model | ['p2p_service', 'p2p_service', 'p2p_service', 'p2p_service', 'p2p_service', 'p2p_service', 'p2p_service', 'p2p_service'] | OK |
| IV.E | margin > random 25/25, Wilcoxon p<0.001, t p ≤ 0.037 | (25, '6.0e-08', 0.0086) | OK |
| IV.E | cluster_margin > random 25/25, Wilcoxon p<0.001, t p ≤ 0.037 | (25, '6.0e-08', 0.0366) | OK |
| IV.E | core-set worse from 1k, p ≤ 0.002 | ['1.4e-03', '2.1e-04', '2.1e-04', '8.3e-04'] | OK |
| IV.E | no cp: full 0.710; margin & cm > random from 500; 10k cm 0.673 vs 0.659 | (0.71, 0.673, 0.659) | OK |
| Table VI | no cp row .547/.582/.659/.673 | [0.547, 0.582, 0.659, 0.673] | OK |
| Table VI | main row .766/.819/.837/.870 | [0.766, 0.819, 0.837, 0.87] | OK |
| Table VII | acc all 0.889/F1 0.874; active acc 0.884/F1 0.870 | (0.889, 0.884) | OK |
| Table III | random [0.651, 0.721, 0.766, 0.812, 0.837] | [0.651, 0.721, 0.766, 0.812, 0.837] | OK |
| Table III | random_strat [0.669, 0.737, 0.766, 0.815, 0.839] | [0.669, 0.737, 0.766, 0.815, 0.839] | OK |
| Table III | cluster [0.691, 0.738, 0.774, 0.811, 0.838] | [0.691, 0.738, 0.774, 0.811, 0.838] | OK |
| Table III | kcenter [0.635, 0.662, 0.691, 0.731, 0.781] | [0.635, 0.662, 0.691, 0.731, 0.781] | OK |
| Table III | entropy [0.682, 0.731, 0.777, 0.82, 0.831] | [0.682, 0.731, 0.777, 0.82, 0.831] | OK |
| Table III | margin [0.702, 0.77, 0.814, 0.851, 0.868] | [0.702, 0.77, 0.814, 0.851, 0.868] | OK |
| Table III | cluster_margin [0.705, 0.767, 0.819, 0.858, 0.87] | [0.705, 0.767, 0.819, 0.858, 0.87] | OK |
| Table IV | per-type F1 random / cluster-margin (2,000) / all labels | {'exchange': (0.836, 0.861, 0.905), 'gambling': (0.818, 0.837, 0.89), 'mining': (0.901, 0.935, 0.96), 'mixer': (0.792, 0.861, 0.866), 'p2p_service': (0.573, 0.675, 0.729), 'darknet': (0.699, 0.755, 0.844), 'ransomware_scam': (0.759, 0.829, 0.916), 'service_other': (0.753, 0.8, 0.886)} | OK |
| Table III | std ≤ 0.024 (500+) | 0.024 | OK |
| IV.E | leakage: no unseen service in the pool; 9 of 5,310 identical (0.17%) [address overlap needs the address column] | (0, 9) | OK |
| IV.E | extra trees: margin & cm > random at every budget ≥500 | {'cluster_margin': {250: 0.592, 500: 0.659, 1000: 0.707, 2000: 0.76, 5000: 0.816, 10000: 0.849}, 'margin': {250: 0.592, 500: 0.653, 1000: 0.699, 2000: 0.754, 5000: 0.818, 10000: 0.851}, 'random': {250: 0.532, 500: 0.6, 1000: 0.639, 2000: 0.69, 5000: 0.75, 10000: 0.784}} | OK |
| IV.E | batch 1,000: above random at every budget ≥1,000 | {'cluster_margin': {250: 0.599, 500: 0.717, 1000: 0.766, 2000: 0.811, 5000: 0.855, 10000: 0.872}, 'margin': {250: 0.599, 500: 0.701, 1000: 0.767, 2000: 0.808, 5000: 0.85, 10000: 0.866}} | OK |
| Table II | 2,000 labels: LightGBM 0.828 > XGBoost 0.820 > RF 0.792; 90%: RF 0.927 vs LightGBM 0.919 | (0.828, 0.82, 0.792, 0.927, 0.919) | OK |
| III.C | entities 64,152; exchanges 68%; darknet 102, ransomware 54, mining 47 | (64152, 68, 102, 54, 47) | OK |
| III.G | entity full-label macro F1 0.665 | 0.6645 | OK |
| Table V | random [0.4, 0.424, 0.445, 0.492, 0.543] | [0.4, 0.424, 0.445, 0.492, 0.543] | OK |
| Table V | cluster [0.411, 0.447, 0.487, 0.53, 0.579] | [0.411, 0.447, 0.487, 0.53, 0.579] | OK |
| Table V | uncertainty [0.417, 0.443, 0.463, 0.538, 0.641] | [0.417, 0.443, 0.463, 0.538, 0.641] | OK |
| Table V | cluster_unc [0.434, 0.468, 0.522, 0.611, 0.651] | [0.434, 0.468, 0.522, 0.611, 0.651] | OK |
| IV.D | 10%: cm 98%, margin 96%, random 82% of full | [98, 96, 82] | OK |
| IV.D | rare in labelled set at 10%: random 37, cm 171, margin 193 | [36.7, 171.3, 193.0] | OK |
| IV.D | rare F1 0.22→0.41; mining 0.18→0.47; ransomware 0.43→0.72 | [[0.22, 0.18, 0.43], [0.41, 0.47, 0.72]] | OK |
| IV.D | darknet F1 ≤ 0.11 any strategy/budget | 0.093 | OK |
| IV.E | entities: cm > random in 15/15, Wilcoxon p<0.001 | (15, 15, '6.1e-05') | OK |
| IV.E | entities: cm > margin in 14/15, Wilcoxon p<0.001 | (14, '1.2e-04') | OK |
| Abstract | entities 5%: cm 0.611 > random 10% 0.543 | (0.611, 0.543) | OK |
