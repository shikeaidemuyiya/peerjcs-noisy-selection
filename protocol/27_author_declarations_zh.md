# 27 作者信息与声明（PeerJ CS 投稿系统填写用）

> 2026-12-22 ｜ 来源：用户确认（顺序、邮箱、通讯、单位、ORCID、AI 披露、无推荐审稿人、无基金、APC 可接受）
> 已写入：`Stage1_Protocol_EN_v4.md` 头部作者块 + §4 Declarations

## 1. 作者与顺序（共 6 位，按此顺序）

| # | 姓名（拼音/英文署名） | 邮箱 | 单位 | 角色 | ORCID |
|---|---|---|---|---|---|
| 1 | Peng Wei（魏鹏） | weipeng@hrbiit.edu.cn | Harbin Information Engineering University, Harbin 150025, China | **通讯作者** | 0009-0007-7094-6466 |
| 2 | Hao Jiang（姜浩） | jianghao@hrbiit.edu.cn | 同上 | 共同作者 | 未提供（投稿系统可留空） |
| 3 | Jiaqi Li（李佳琪） | lijiaqihxc@163.com | 同上 | 共同作者 | 未提供 |
| 4 | Yunjie Gao（高云杰） | hxcgaoyunjie@163.com | 同上 | 共同作者 | 未提供 |
| 5 | Shiqi Huang（黄诗淇） | chuyunmu1124@163.com | 同上 | 共同作者 | 未提供 |
| 6 | He Wang（王贺） | wh059872@163.com | 同上 | 共同作者 | 未提供 |

> 注意：① 李佳琪邮箱已规范为 `lijiaqihxc@163.com`（去掉原文中间空格）；② 单位英文名按 `Harbin Information Engineering University` 写入，提交前请对照学校官方英文名确认（如学校官方用 `Harbin Institute of Information Technology` 等，请告知我替换）；③ 其余 5 位作者如要补 ORCID，发我即可加上；④ 成员身份/地址如需补充（如街道、邮编写法）也可后补。

## 2. 作者贡献（CRediT，已写入协议头部，顺序同上）

- **Peng Wei**：Conceptualization, Methodology, Software, Formal analysis, Data curation, Writing – original draft, Writing – review & editing, Supervision, Project administration；通讯作者。
- **Hao Jiang**：Conceptualization, Methodology, Validation, Writing – review & editing, Supervision。
- **Jiaqi Li**：Investigation, Data curation, Formal analysis, Validation, Writing – review & editing。
- **Yunjie Gao**：Software, Investigation, Formal analysis, Visualization, Writing – review & editing。
- **Shiqi Huang**：Investigation, Validation, Resources, Writing – review & editing。
- **He Wang**：Investigation, Data curation, Visualization, Writing – review & editing。

（分工为按角色合理拟定，如与实际贡献不符，告诉我改哪一项即可。）

## 3. 声明段（英文，可直接粘贴投稿系统 / 协议 §4 已含）

**Funding**
> This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Competing interests**
> The authors declare that they have no competing interests. The article processing charge (USD 2,370) is covered by the authors.

**Data availability**
> All datasets are public OpenML benchmarks (IDs, versions and SHA256 hashes in Appendix A / `data/frozen/confirmatory_datasets_frozen.json`). All data are real: pilot and confirmatory results are produced by the executed analysis pipeline, with no synthetic or fabricated values (the only synthetic data are explicit worst-case timing fixtures in `code/bench_throughput.py`, never used for empirical results). Code, configurations, frozen splits/noise realisations, pilot calibration outputs and protocols are archived at GitHub https://github.com/shikeaidemuyiya/peerjcs-noisy-selection (release `v1.0.0-stage1`, commit `9432ecf5f73c936309fcc427fbe7f2c81c039b66`) and Zenodo, DOI 10.5281/zenodo.25481372 (concept DOI 10.5281/zenodo.25481371). Confirmatory outputs will be added to the same archive after In-Principle Acceptance.

**Code availability**
> MIT-licensed code: https://github.com/shikeaidemuyiya/peerjcs-noisy-selection ; Zenodo DOI 10.5281/zenodo.25481372.

**Ethics**
> Only public, de-identified OpenML benchmark datasets are used; no human subjects and no ethics approval are required.

**Use of AI tools（AI 披露）**
> During the preparation of this work the authors used an AI assistant for code drafting and debugging, literature-search scripting assistance, generation of tables and figures (plotting and layout scripts), and language editing. The AI tool is not an author and did not contribute to the study's conclusions. All AI-assisted outputs were reviewed and verified by the authors, who take full responsibility for the content of the publication.

**Suggested reviewers**
> None.

## 4. 投稿系统其它字段

| 字段 | 填写值 |
|---|---|
| Article type | Registered Report — Stage 1（无该选项则 Research Article + 备注 "Stage 1 Registered Report, request RR review"） |
| Title | When Noisy Validation Misleads: A Pre-Registered Audit of Model Selection under Label Noise in Tabular Learning |
| Pre-registration / archive link | https://doi.org/10.5281/zenodo.25481372 （GitHub：https://github.com/shikeaidemuyiya/peerjcs-noisy-selection） |
| 推荐审稿人 | 不填（无） |
| APC | 已接受（$2,370，作者承担） |
| 附件 | 协议 PDF（由 `Stage1_Protocol_EN_v4.md` 转换）、补充材料（SHA256 表 `24`、pilot 标定 `results/calibration.json`） |
