# GAIA 评测

用 [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) 的公开题看 KAIgent 做难题的水平。只测完整版，每题跑 1 遍。

**题目和答案不能公开。** 它们只在本机的 `datasets/` 和 `evaluation/runs/` 里，两个目录都不进 git。这里只公开抽中的编号，屏幕和汇总里也只有编号和数字。

## 题目

- 来自 2023 validation，共 165 题，版本 `682dd723ee1e1697e00360edccf2366dc8418dd9`。
- 候选是没有附件、或附件是图片（png、jpg）的 137 题。表格、音频、压缩包等附件 KAIgent 不能上传，所以排除。
- 按 1、2、3 级在候选里的比例抽 50 题，另外每级抽 1 题用来试跑。规则和种子写在 [sample.py](sample.py) 里，只抽一次，编号在 [sample.json](sample.json) 里。

| 级别 | 候选 | 正式 | 试跑 |
|---|---:|---:|---:|
| 1 级 | 44 | 16 | 1 |
| 2 级 | 73 | 27 | 1 |
| 3 级 | 20 | 7 | 1 |

只抽了 50 题，又排除了其他附件，**结果不能和官方排行榜比**。

## 提问和判分

- 提问是官方的作答要求加上题目原文，图片一起发送，没有别的提示。
- 判分用官方公开的规则：数字比数值，列表逐项比，字符串去掉空白、标点和大小写再比。
- 作答要求和判分规则来自[官方排行榜](https://huggingface.co/spaces/gaia-benchmark/leaderboard/tree/9f133d71362e77b3539f1514f31b9c101a545fec)的 `content.py` 和 `scorer.py`，许可证是 Apache-2.0，全文见 [LICENSE-APACHE](LICENSE-APACHE)，改动写在 [scorer.py](scorer.py) 开头。
- 从回答里取最后一个 `FINAL ANSWER:` 后面的一行，去掉 Markdown 的星号和反引号。没有的记成格式错误，也算答错。

## 防泄露

GAIA 的题目和答案在网上有很多份。工具结果或网址里出现 GAIA 的数据集、排行榜、论文、任何一题的编号，或者这道题的大段原文，就当作不存在，并记下来，在汇总里单独列出。规则在 [guard.py](guard.py) 里，宁可多屏蔽。改写过的题目认不出来。

## 运行

每题都是全新的会话、记忆和文件夹，和 [v1](../v1/README.md) 用同一套隔离、费用上限和续跑。中断后运行同一条命令接着跑。

```powershell
uv run python -m evaluation.gaia.run gaia-50 --dry-run   # 只列出编号，不调用模型
uv run python -m evaluation.gaia.run gaia-50 --trial     # 试跑 3 题
uv run python -m evaluation.gaia.run gaia-50             # 正式 50 题，默认并发 20，上限 3 美元
uv run python -m evaluation.gaia.report gaia-50          # 重新判分，不调用模型
```
