# 智能体自进化算法探索：反思式策略进化（RSE）

第 17 周课程项目。提出并实现 **Reflective Strategy Evolution (RSE)**，在 4 类上下文老虎机基准上与 4 个基线算法、3 个消融变体比较。

## 快速运行

```bash
PYTHONPATH=src python src/run_experiments.py --seeds 10 --rounds 1000 --output results
python -m unittest discover -s tests -v
python docs/make_report.py
```

需要 Python 3.10+ 与 NumPy，无需 LLM API Key。

## 核心结果（10 个随机种子，1000 轮平均奖励）

| 任务 | Random | UCB | Linear-eps | EvolutionOnly | RSE |
| --- | --- | --- | --- | --- | --- |
| 线性上下文 | 0.4852 | 0.5008 | 0.6559 | 0.7291 | **0.8045** |
| 非线性上下文 | 0.4873 | 0.4996 | 0.6478 | 0.6963 | **0.7769** |
| 稀疏奖励 | 0.2801 | 0.3151 | 0.5778 | 0.5297 | **0.6861** |
| 非平稳突变 | 0.4923 | 0.5200 | 0.6146 | 0.6783 | **0.7613** |

详细分析、消融实验和查询成本讨论见 [`报告.md`](报告.md)。

## 目录

- `src/environments.py`：4 个基准环境与 63 维特征构造
- `src/agents.py`：RSE、消融变体与基线算法
- `src/run_experiments.py`：公共随机数评测与 CSV 导出
- `tests/test_core.py`：4 个核心单元测试
- `results/`：320 次运行原始明细、汇总表、元数据和 SVG 对比图
- `docs/make_report.py`：从实验结果生成报告和图表
