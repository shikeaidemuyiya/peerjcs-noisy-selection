# 24 G1 冻结清单：确认性数据集（20 + 8 备选）核验与 SHA256

> 日期：2026-12-21 ｜ 脚本：`prepare_confirmatory_data.py` + `finalize_confirmatory_freeze.py` ｜ 机器可读：`data/frozen/confirmatory_datasets_frozen.json`
> 缓存位置：`D:\trae-workspace\data\openml\{id}\dataset_{id}.pq`（OpenML parquet，`data_id` 与版本固定）
> 性质：只做**下载 + 模式/纳入条件核验 + SHA256**；**未拟合任何模型、未注入噪声、未运行确认性分析**。

## 1. 纳入条件（实际数据核验，全部逐项执行）

n∈[500, 10000]；原始特征数（不含目标）≤60；one-hot 后维度 ≤60；缺失值 = 0；二分类 K=2 / 多分类 K∈[3,10]；类别型特征最大基数 ≤20；最小类样本数 ≥5。

## 2. 确认性二分类（10）

| # | 数据集 | OpenML ID | 版本 | n | 原始 d | one-hot d | 最大类别基数 | 最小类 | SHA256（parquet） |
|---|---|---|---|---|---|---|---|---|---|
| B1 | diabetes | 37 | 1 | 768 | 8 | 8 | 0 | — | `4afd14f6318d2954a00fbd58ebe8427b73aa6b7ef9a1aac1ec1b88372b4a5cef` |
| B2 | phoneme | 1489 | 1 | 5404 | 5 | 5 | 0 | — | `35ff4070f59b86a45fa21c6ce16a49ace015f8633cc36fc6b795a6b918bba55d` |
| B3 | spambase | 44 | 1 | 4601 | 57 | 57 | 0 | — | `29278bca8c20ebcef7ce5e7e52f56ad18c5753fe5ec8355e981071ba139bfa54` |
| B4 | wilt | 40983 | 2 | 4839 | 5 | 5 | 0 | — | `382052803b0b6c7746231791bea569ba841d4538735f97ac685d3f0dfd410a70` |
| B5 | churn | 40701 | 1 | 5000 | 20 | 33 | 10 | — | `88e0922fd98825cd4a1fc7acb8a9a7730d9b30aac7c6c3418f77b3c42cbfd89b` |
| B6 | qsar-biodeg | 1494 | 1 | 1055 | 41 | 41 | 0 | — | `f05e986f475346d3142dcac8a22ccbcf0c63666517e9f5ce7cded692ca2df7d3` |
| B7 | banknote-authentication | 1462 | 1 | 1372 | 4 | 4 | 0 | — | `94ae64cb943d0bfe292167ce3dfb562f7c0dea707da055a904948d9cd1a2aa17` |
| B8 | tic-tac-toe | 50 | 1 | 958 | 9 | 27 | 3 | — | `a9f22be92a8643e27a252d909f965a29e96b6cd3b364a202a9d7175c08fdb293` |
| B9 | steel-plates-fault | 1504 | 1 | 1941 | 33 | 33 | 0 | — | `e38686fee6cb3d21d756dbd68353ea6b4df7eec8de26056186c6886d2fbb078c` |
| B10 | monks-problems-1 | 333 | 1 | 556 | 6 | 17 | 4 | — | `ff426d7c77270812f19bb4fbf3c6e4b40db1ceeffe1c59aecfd03d234364453b` |

（最小类列：全数值数据集的类计数等见 `confirmatory_datasets_frozen.json` 的 `min_class_count`；均 ≥5。）

## 3. 确认性多分类（10）

| # | 数据集 | OpenML ID | 版本 | n | 原始 d | one-hot d | K | 最大类别基数 | SHA256（parquet） |
|---|---|---|---|---|---|---|---|---|---|
| M1 | vehicle | 54 | 1 | 846 | 18 | 18 | 4 | 0 | `240c7d30b152b614a514e07303e86d502486230e69aef60efcf52d4fa9e4ed65` |
| M2 | segment | 36 | 1 | 2310 | 19 | 19 | 7 | 0 | `d409bae2f03ac890aacfae0d567ee0351fab37800bf199ddafd2adf1d9b931a5` |
| M3 | satimage | 182 | 1 | 6430 | 36 | 36 | 6 | 0 | `ec067ed842eab703200e3531fb5a490c081e656c13837a7bfbfa828bc7e34e17` |
| M4 | cmc | 23 | 1 | 1473 | 9 | 24 | 3 | 4 | `e27aa2f656cddac85adabdc4d2d4398656b9d499b4efce447640b15549cd5640` |
| M5 | mfeat-morphological | 18 | 1 | 2000 | 6 | 6 | 10 | 0 | `9b2383850f9b976dfd1db58a3bf469972c2955d035b9eeffb8388cfd10b4d578` |
| M6 | car | 21 | 1 | 1728 | 6 | 21 | 4 | 4 | `a32c63d1557ed7c4f373a5b7bd69cc609f88aa9e36f0240158526b41aff0970e` |
| M7 | balance-scale | 11 | 1 | 625 | 4 | 4 | 3 | 0 | `ff6000f4086ffc8540a891c2eecd5692080c85226e30f5aa6e54ed6d7905ea2c` |
| M8 | yeast | 181 | 1 | 1484 | 8 | 8 | 10 | 0 | `60b85792a14915f53c2e059e90c14259b2fee2c509afaa04ed2d19e6d390a7fb` |
| M9 | led7 | 40678 | 1 | 3200 | 7 | 14 | 10 | 2 | `9583a0eaaa254c6a5b55dcc095fb5b7e52b839d375016e3ee4d199122a1ab7f4` |
| M10 | wall-robot-navigation | 1497 | 1 | 5456 | 24 | 24 | 4 | 0 | `5f112f30c4cd2fed607c0a0d2ea4bf985c3859a49456aca8f2deb9b86289bc08` |

## 4. 备选（8，按序补位）

| # | 数据集 | OpenML ID | 版本 | n | 原始 d / one-hot | K | SHA256（parquet） |
|---|---|---|---|---|---|---|---|
| B-U1 | pc1 | 1068 | 1 | 1109 | 21 / 21 | 2 | `e3397e9842c15d6f07d72f4a3cfde9394db396718043c574dd17fc1323e16e2f` |
| B-U2 | ilpd | 1480 | 1 | 583 | 10 / 11 | 2 | `ce67c4d13f864458bac48fa9b126c20e00060c60883c2c1d0d91c01aca853bf7` |
| B-U3 | Australian | 40981 | 4 | 690 | 14 / 42 | 2 | `ac9e079d7f2864cd5d629f3455ac60cae86114fcc45a7c656d326070775042be` |
| B-U4 | twonorm | 1507 | 1 | 7400 | 20 / 20 | 2 | `7f7141540358a8e909aee2f159abcd7cfad8a060ca74989d5c5b00875866cf81` |
| M-U1 | wine-quality-red | 40691 | 1 | 1599 | 11 / 11 | 6 | `d9c2bc8bf6e28ba041671b82cdf881722e4979df67956778bee5e5084a5bd3ba` |
| M-U2 | wine-quality-white | 40498 | 1 | 4898 | 11 / 11 | 7 | `b9532451c26ce6e7825aa03e7bd12f58a6f19a096e1f9d062accdd7758a54cd5` |
| M-U3 | analcatdata_dmft | 469 | 1 | 797 | 4 / 21 | 6 | `e0202b33dad1fb0463b77327f08332afe35596a108918488a945c91ae54be70e` |
| M-U4 | page-blocks | 30 | 1 | 5473 | 10 / 10 | 5 | `e5ab93e18918ad73e5cee057ff953e5045a45308812ed8c15e3e70e8967ec012` |

## 5. 冻结核验中被排除的候选（4）与补位记录

| 数据集 | OpenML ID | n | 原始 d | one-hot d | 排除原因 |
|---|---|---|---|---|---|
| credit-g | 31 | 1000 | 20 | 61 | one-hot 维度 61 > 60 |
| kr-vs-kp | 3 | 3196 | 36 | 73 | one-hot 维度 73 > 60 |
| synthetic_control | 377 | 600 | 61 | 660 | d_feat=61>60；含 600 级类别/标识列 |
| eucalyptus | 188 | 736 | 19 | 91 | 缺失 448；最大基数 27；one-hot 91 |

**补位**（按预声明规则，在 Stage 1 提交前、未见任何确认性结果时完成）：
- 二分类：steel-plates-fault（1504）补入正式 10；monks-problems-1（333，二次备选）补入正式 10；
- 多分类备选：page-blocks（30）补入 M-U4（synthetic_control 原为 M-U1 备选，排除后由 page-blocks 顶上，其余顺延重排为 M-U1 wine-quality-red、M-U2 wine-quality-white、M-U3 analcatdata_dmft、M-U4 page-blocks）；
- 这套替换只影响数据集身份，不改任何假设、终点、检验数或分析计划。

## 6. 复核方法（任何人可复现）

1. 运行 `python code/prepare_confirmatory_data.py`：按 `data_id` 从 OpenML API 取 `parquet_url` 下载到 `D:\trae-workspace\data\openml\{id}\dataset_{id}.pq`，读入 pandas，逐项检查第 1 节条件，算 SHA256；
2. 运行 `python code/finalize_confirmatory_freeze.py`：应用补位，输出 `data/frozen/confirmatory_datasets_frozen.json`（含每个数据集的 n、d、K、类计数、最大基数、缺失数、SHA256、OpenML md5）。
