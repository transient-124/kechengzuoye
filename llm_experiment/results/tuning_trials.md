# 调参搜索完整记录

每组方法 12 次随机搜索，代理预算 20M tokens，种子 0，按最终验证损失排序。

## Muon 标准（muon_std）

| 排名 | run_id | 状态 | 验证损失 | 超参 |
|---|---|---|---|---|
| 1 | tune_muon_std_t09 | ok | 4.6354 | {"lr_muon": 0.032803, "wd": 0.1, "momentum": 0.9, "lr_sgd": 0.029877} |
| 2 | tune_muon_std_t03 | ok | 4.8705 | {"lr_muon": 0.048162, "wd": 0.01, "momentum": 0.95, "lr_sgd": 0.029136} |
| 3 | tune_muon_std_t07 | ok | 4.8776 | {"lr_muon": 0.011127, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.022849} |
| 4 | tune_muon_std_t01 | ok | 4.8977 | {"lr_muon": 0.038922, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.034089} |
| 5 | tune_muon_std_t05 | ok | 5.1187 | {"lr_muon": 0.022325, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.016534} |
| 6 | tune_muon_std_t06 | ok | 5.1469 | {"lr_muon": 0.045299, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.020005} |
| 7 | tune_muon_std_t11 | ok | 5.1946 | {"lr_muon": 0.007667, "wd": 0.2, "momentum": 0.99, "lr_sgd": 0.011266} |
| 8 | tune_muon_std_t08 | ok | 5.3696 | {"lr_muon": 0.006405, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.008663} |
| 9 | tune_muon_std_t04 | ok | 5.6521 | {"lr_muon": 0.011716, "wd": 0.2, "momentum": 0.9, "lr_sgd": 0.004132} |
| 10 | tune_muon_std_t02 | ok | 5.8839 | {"lr_muon": 0.003957, "wd": 0.1, "momentum": 0.9, "lr_sgd": 0.003189} |
| 11 | tune_muon_std_t10 | ok | 5.9119 | {"lr_muon": 0.005267, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.003843} |
| 12 | tune_muon_std_t00 | ok | 5.9396 | {"lr_muon": 0.045497, "wd": 0.2, "momentum": 0.9, "lr_sgd": 0.00308} |

## Muon 无 wd（muon_nowd）

| 排名 | run_id | 状态 | 验证损失 | 超参 |
|---|---|---|---|---|
| 1 | tune_muon_nowd_t09 | ok | 4.3311 | {"lr_muon": 0.037585, "momentum": 0.9, "lr_sgd": 0.090327} |
| 2 | tune_muon_nowd_t11 | ok | 4.5130 | {"lr_muon": 0.007946, "momentum": 0.95, "lr_sgd": 0.052659} |
| 3 | tune_muon_nowd_t08 | ok | 4.6099 | {"lr_muon": 0.023105, "momentum": 0.9, "lr_sgd": 0.026244} |
| 4 | tune_muon_nowd_t07 | ok | 4.6259 | {"lr_muon": 0.022414, "momentum": 0.9, "lr_sgd": 0.025292} |
| 5 | tune_muon_nowd_t02 | ok | 4.6668 | {"lr_muon": 0.016295, "momentum": 0.99, "lr_sgd": 0.052446} |
| 6 | tune_muon_nowd_t05 | ok | 4.7417 | {"lr_muon": 0.039001, "momentum": 0.99, "lr_sgd": 0.054999} |
| 7 | tune_muon_nowd_t01 | ok | 4.9736 | {"lr_muon": 0.012443, "momentum": 0.99, "lr_sgd": 0.018784} |
| 8 | tune_muon_nowd_t03 | ok | 5.0502 | {"lr_muon": 0.025157, "momentum": 0.9, "lr_sgd": 0.010407} |
| 9 | tune_muon_nowd_t10 | ok | 5.2260 | {"lr_muon": 0.018999, "momentum": 0.9, "lr_sgd": 0.007684} |
| 10 | tune_muon_nowd_t04 | ok | 5.3134 | {"lr_muon": 0.012996, "momentum": 0.95, "lr_sgd": 0.007354} |
| 11 | tune_muon_nowd_t00 | ok | 5.6249 | {"lr_muon": 0.027488, "momentum": 0.9, "lr_sgd": 0.004227} |
| 12 | tune_muon_nowd_t06 | ok | 6.2044 | {"lr_muon": 0.03561, "momentum": 0.99, "lr_sgd": 0.003161} |

## Muon NS-1（muon_ns1）

| 排名 | run_id | 状态 | 验证损失 | 超参 |
|---|---|---|---|---|
| 1 | tune_muon_ns1_t08 | ok | 5.4232 | {"lr_muon": 0.003926, "wd": 0.1, "momentum": 0.9, "lr_sgd": 0.014255} |
| 2 | tune_muon_ns1_t05 | ok | 5.6006 | {"lr_muon": 0.04281, "wd": 0.1, "momentum": 0.9, "lr_sgd": 0.064509} |
| 3 | tune_muon_ns1_t09 | ok | 5.6098 | {"lr_muon": 0.004362, "wd": 0.05, "momentum": 0.95, "lr_sgd": 0.013239} |
| 4 | tune_muon_ns1_t11 | ok | 5.6585 | {"lr_muon": 0.004476, "wd": 0.1, "momentum": 0.99, "lr_sgd": 0.021539} |
| 5 | tune_muon_ns1_t06 | ok | 5.6806 | {"lr_muon": 0.003258, "wd": 0.05, "momentum": 0.9, "lr_sgd": 0.008512} |
| 6 | tune_muon_ns1_t01 | ok | 5.7346 | {"lr_muon": 0.005645, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.012876} |
| 7 | tune_muon_ns1_t07 | ok | 5.7858 | {"lr_muon": 0.006824, "wd": 0.2, "momentum": 0.9, "lr_sgd": 0.007413} |
| 8 | tune_muon_ns1_t10 | ok | 5.8361 | {"lr_muon": 0.026981, "wd": 0.1, "momentum": 0.9, "lr_sgd": 0.020899} |
| 9 | tune_muon_ns1_t02 | ok | 5.9079 | {"lr_muon": 0.025829, "wd": 0.1, "momentum": 0.95, "lr_sgd": 0.023065} |
| 10 | tune_muon_ns1_t00 | ok | 6.1721 | {"lr_muon": 0.009532, "wd": 0.05, "momentum": 0.99, "lr_sgd": 0.034367} |
| 11 | tune_muon_ns1_t04 | ok | 6.2934 | {"lr_muon": 0.019631, "wd": 0.2, "momentum": 0.99, "lr_sgd": 0.009003} |
| 12 | tune_muon_ns1_t03 | ok | 6.3148 | {"lr_muon": 0.031924, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.006174} |

## Muon NS-3（muon_ns3）

| 排名 | run_id | 状态 | 验证损失 | 超参 |
|---|---|---|---|---|
| 1 | tune_muon_ns3_t06 | ok | 4.9656 | {"lr_muon": 0.00428, "wd": 0.05, "momentum": 0.9, "lr_sgd": 0.017466} |
| 2 | tune_muon_ns3_t00 | ok | 4.9656 | {"lr_muon": 0.015232, "wd": 0.05, "momentum": 0.95, "lr_sgd": 0.039844} |
| 3 | tune_muon_ns3_t09 | ok | 5.0575 | {"lr_muon": 0.041861, "wd": 0.01, "momentum": 0.95, "lr_sgd": 0.0513} |
| 4 | tune_muon_ns3_t07 | ok | 5.1243 | {"lr_muon": 0.014482, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.016585} |
| 5 | tune_muon_ns3_t10 | ok | 5.1749 | {"lr_muon": 0.003865, "wd": 0.01, "momentum": 0.99, "lr_sgd": 0.079174} |
| 6 | tune_muon_ns3_t05 | ok | 5.2301 | {"lr_muon": 0.007709, "wd": 0.1, "momentum": 0.99, "lr_sgd": 0.016405} |
| 7 | tune_muon_ns3_t01 | ok | 5.3181 | {"lr_muon": 0.012342, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.010211} |
| 8 | tune_muon_ns3_t04 | ok | 5.3702 | {"lr_muon": 0.01523, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.010678} |
| 9 | tune_muon_ns3_t11 | ok | 5.4559 | {"lr_muon": 0.028722, "wd": 0.05, "momentum": 0.95, "lr_sgd": 0.01229} |
| 10 | tune_muon_ns3_t03 | ok | 5.5831 | {"lr_muon": 0.028601, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.007599} |
| 11 | tune_muon_ns3_t02 | ok | 5.9453 | {"lr_muon": 0.003985, "wd": 0.05, "momentum": 0.9, "lr_sgd": 0.003437} |
| 12 | tune_muon_ns3_t08 | ok | 6.0812 | {"lr_muon": 0.015043, "wd": 0.05, "momentum": 0.99, "lr_sgd": 0.004349} |

## 动量 SGD（sgd）

| 排名 | run_id | 状态 | 验证损失 | 超参 |
|---|---|---|---|---|
| 1 | tune_sgd_t09 | ok | 5.8932 | {"lr_sgd": 0.015023, "momentum": 0.9} |
| 2 | tune_sgd_t02 | ok | 5.9040 | {"lr_sgd": 0.015002, "momentum": 0.9} |
| 3 | tune_sgd_t01 | ok | 5.9052 | {"lr_sgd": 0.09186, "momentum": 0.9} |
| 4 | tune_sgd_t00 | ok | 6.1506 | {"lr_sgd": 0.022044, "momentum": 0.99} |
| 5 | tune_sgd_t03 | ok | 6.1521 | {"lr_sgd": 0.071567, "momentum": 0.9} |
| 6 | tune_sgd_t11 | ok | 6.1991 | {"lr_sgd": 0.023478, "momentum": 0.99} |
| 7 | tune_sgd_t05 | ok | 6.2297 | {"lr_sgd": 0.098272, "momentum": 0.9} |
| 8 | tune_sgd_t07 | ok | 6.3600 | {"lr_sgd": 0.010472, "momentum": 0.99} |
| 9 | tune_sgd_t06 | ok | 6.4868 | {"lr_sgd": 0.091739, "momentum": 0.99} |
| 10 | tune_sgd_t04 | ok | 6.8951 | {"lr_sgd": 0.112019, "momentum": 0.99} |
| 11 | tune_sgd_t08 | diverged | — | {"lr_sgd": 0.171765, "momentum": 0.9} |
| 12 | tune_sgd_t10 | diverged | — | {"lr_sgd": 0.942481, "momentum": 0.99} |

## Muon 全 2D（muon_all2d）

| 排名 | run_id | 状态 | 验证损失 | 超参 |
|---|---|---|---|---|
| 1 | tune_muon_all2d_t05 | ok | 3.5713 | {"lr_muon": 0.004757, "wd": 0.2, "momentum": 0.9, "lr_sgd": 0.011433} |
| 2 | tune_muon_all2d_t11 | ok | 3.7182 | {"lr_muon": 0.007212, "wd": 0.01, "momentum": 0.95, "lr_sgd": 0.021942} |
| 3 | tune_muon_all2d_t02 | ok | 3.7225 | {"lr_muon": 0.003951, "wd": 0.1, "momentum": 0.95, "lr_sgd": 0.022608} |
| 4 | tune_muon_all2d_t03 | ok | 3.7501 | {"lr_muon": 0.007838, "wd": 0.1, "momentum": 0.9, "lr_sgd": 0.003648} |
| 5 | tune_muon_all2d_t09 | ok | 3.8073 | {"lr_muon": 0.010183, "wd": 0.2, "momentum": 0.9, "lr_sgd": 0.004754} |
| 6 | tune_muon_all2d_t08 | ok | 3.8144 | {"lr_muon": 0.006713, "wd": 0.1, "momentum": 0.99, "lr_sgd": 0.016278} |
| 7 | tune_muon_all2d_t06 | ok | 4.0475 | {"lr_muon": 0.010017, "wd": 0.2, "momentum": 0.95, "lr_sgd": 0.028843} |
| 8 | tune_muon_all2d_t01 | ok | 4.1073 | {"lr_muon": 0.012039, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.004655} |
| 9 | tune_muon_all2d_t07 | ok | 4.1202 | {"lr_muon": 0.014471, "wd": 0.01, "momentum": 0.9, "lr_sgd": 0.022721} |
| 10 | tune_muon_all2d_t04 | ok | 7.1585 | {"lr_muon": 0.023022, "wd": 0.2, "momentum": 0.95, "lr_sgd": 0.087959} |
| 11 | tune_muon_all2d_t00 | ok | 13.7757 | {"lr_muon": 0.02775, "wd": 0.1, "momentum": 0.95, "lr_sgd": 0.046996} |
| 12 | tune_muon_all2d_t10 | ok | 167.0494 | {"lr_muon": 0.042763, "wd": 0.05, "momentum": 0.99, "lr_sgd": 0.050145} |
