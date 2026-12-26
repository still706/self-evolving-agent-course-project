"""Generate the Chinese project report and comparison figure from results/summary.csv."""
from __future__ import annotations

import csv
from pathlib import Path
import html

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "summary.csv"
REPORT = ROOT / "报告.md"
FIGURE = ROOT / "results" / "reward_comparison.svg"

TASK_LABELS = {
    "linear": "线性上下文",
    "nonlinear": "非线性上下文",
    "sparse": "稀疏奖励",
    "nonstationary": "非平稳（第500轮突变）",
}
AGENT_ORDER = ["Random", "UCB", "Linear-eps", "EvolutionOnly", "RSE-onlineOnly", "RSE-noOnline", "RSE-noRepair", "RSE"]
MAIN_AGENTS = ["Random", "UCB", "Linear-eps", "EvolutionOnly", "RSE"]


def load_summary():
    with SUMMARY.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["task"], r["agent"]): r for r in rows}


def num(row, key):
    return float(row[key]) if row and row.get(key) else None


def fmt(row, key, digits=4):
    value = num(row, key)
    if value is None:
        return "—"
    std = num(row, key + "_std") or 0.0
    return f"{value:.{digits}f} ± {std:.{digits}f}"


def make_table(data, agents, keys, labels, digits=4):
    header = "| 任务 | " + " | ".join(labels[i] for i in range(len(labels))) + " |"
    sep = "|" + "|".join(["---"] * (len(labels) + 1)) + "|"
    lines = [header, sep]
    for task in TASK_LABELS:
        cells = [TASK_LABELS[task]]
        for agent in agents:
            cells.append(fmt(data.get((task, agent)), keys[0] if False else "mean_reward", digits))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_svg(data):
    width, height = 1020, 430
    panel_w, panel_h = 245, 360
    colors = {
        "Random": "#9aa0a6",
        "UCB": "#7aa2f7",
        "Linear-eps": "#f9a825",
        "EvolutionOnly": "#26a69a",
        "RSE": "#e53935",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="Arial,sans-serif" font-size="18" font-weight="bold" fill="#222222">Mean reward by task (10 seeds, 1000 rounds)</text>',
        '<text x="24" y="50" font-family="Arial,sans-serif" font-size="11" fill="#555555">RSE = proposed method; higher is better</text>',
    ]
    for idx, task in enumerate(TASK_LABELS):
        ox = 20 + idx * panel_w
        oy = 70
        parts.append(f'<rect x="{ox}" y="{oy}" width="{panel_w-16}" height="{panel_h}" rx="8" fill="#fafafa" stroke="#dddddd"/>')
        parts.append(f'<text x="{ox+14}" y="{oy+26}" font-family="Arial,sans-serif" font-size="13" font-weight="bold" fill="#222222">{html.escape(task)}</text>')
        base_y = oy + 300
        parts.append(f'<line x1="{ox+18}" y1="{base_y}" x2="{ox+panel_w-32}" y2="{base_y}" stroke="#888888"/>')
        for j, agent in enumerate(MAIN_AGENTS):
            value = num(data.get((task, agent)), "mean_reward") or 0.0
            bar_h = value * 220
            x = ox + 24 + j * 38
            y = base_y - bar_h
            parts.append(f'<rect x="{x}" y="{y:.1f}" width="28" height="{bar_h:.1f}" rx="3" fill="{colors[agent]}"/>')
            parts.append(f'<text x="{x+14}" y="{y-5:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="#333333">{value:.2f}</text>')
            parts.append(f'<text x="{x+14}" y="{base_y+15}" text-anchor="middle" font-family="Arial,sans-serif" font-size="8" fill="#444444">{agent[:7]}</text>')
    legend_x = 24
    for agent in MAIN_AGENTS:
        parts.append(f'<rect x="{legend_x}" y="410" width="12" height="12" fill="{colors[agent]}"/>')
        parts.append(f'<text x="{legend_x+17}" y="420" font-family="Arial,sans-serif" font-size="11" fill="#333333">{agent}</text>')
        legend_x += 145 if agent != "EvolutionOnly" else 180
    parts.append('</svg>')
    FIGURE.write_text("\n".join(parts), encoding="utf-8")


def main():
    data = load_summary()
    make_svg(data)

    lines = []
    lines.append("# 智能体自进化算法探索：反思式策略进化（RSE）")
    lines.append("")
    lines.append("> 课程项目报告｜第 17 周｜学号 25306078｜GitHub 仓库：`https://github.com/still706/self-evolving-agent-course-project`")
    lines.append("")
    lines.append("## 1. 项目概述")
    lines.append("")
    lines.append("本项目提出并实现 **反思式策略进化（Reflective Strategy Evolution, RSE）**：一个把“种群进化”“在线奖励反馈”和“失败对比修复”结合起来的智能体自进化算法。智能体在上下文老虎机任务中逐步改进决策策略；每轮只得到所选动作的奖励，必须从真实反馈中自我修正。")
    lines.append("")
    lines.append("项目在 4 类合成基准任务上与 4 种基线算法比较，并在 RSE 上做 3 项消融实验。所有实验使用 10 个随机种子、每种子 1000 轮，并用公共随机数保证不同算法面对相同的上下文与噪声。")
    lines.append("")
    lines.append("核心结论：RSE 在全部 4 类任务上的平均奖励均高于所有基线；相比只做随机变异的进化基线，提升幅度为 **+0.075 ~ +0.156**。同时，实验也暴露出种群方法查询成本较高的问题，报告对此做了定量分析。")
    lines.append("")
    lines.append("## 2. 算法构思")
    lines.append("")
    lines.append("### 2.1 动机")
    lines.append("")
    lines.append("课程中讲述的智能体自进化思路（如 ACE 的“经验—反思—更新上下文”循环）强调：智能体不应只执行一次动作，而应把执行结果沉淀为可复用的经验，并据此修改后续行为。受此启发，RSE 把一次交互拆成三个互补环节：")
    lines.append("")
    lines.append("1. **在线修正**：用当前奖励与群体平均奖励的差值，立即微调策略参数；")
    lines.append("2. **经验归档**：保存高奖励的 `(上下文, 动作, 奖励)` 三元组，形成精英记忆；")
    lines.append("3. **失败对比修复**：在生成下一代策略时，把弱个体的策略向“记忆中实际有效的动作”方向拉回，而不是盲目变异。")
    lines.append("")
    lines.append("与纯进化算法相比，RSE 的关键区别是：**变异不是随机的，而是由真实失败反馈定向驱动的**。")
    lines.append("")
    lines.append("### 2.2 形式化定义")
    lines.append("")
    lines.append("设上下文为 $s \\in \\mathbb{R}^8$，动作集合为 $A=\\{0,\\dots,5\\}$。定义特征 $\\phi(s,a)$ 为偏置、动作 one-hot 以及上下文与动作的交互项，共 63 维。每个个体 $i$ 持有一个线性策略：")
    lines.append("")
    lines.append("$$\\pi_i(s)=\\arg\\max_{a\\in A} w_i^\\top \\phi(s,a)$$")
    lines.append("")
    lines.append("种群规模 $P=16$，每 $G=20$ 轮进化一次。每轮按当前最优个体选择评估动作，同时让种群成员与环境交互并收集奖励。")
    lines.append("")
    lines.append("**在线奖励中心更新**：")
    lines.append("")
    lines.append("$$w_i \\leftarrow w_i + \\eta (r_i - \\bar r)\\phi(s,a_i)$$")
    lines.append("")
    lines.append("其中 $\\bar r$ 为本轮种群平均奖励，$\\eta=0.06$。这种更新把“高于平均的动作”强化，把“低于平均的动作”抑制。")
    lines.append("")
    lines.append("**失败对比修复**：从精英档案中抽样一条成功经验 $(s,a^+,r^+)$；若个体当前偏好动作 $a^-=\\pi_i(s)\\neq a^+$，则执行：")
    lines.append("")
    lines.append("$$w_i \\leftarrow w_i + \\rho\\bigl(\\phi(s,a^+)-\\phi(s,a^-)\\bigr)$$")
    lines.append("")
    lines.append("其中 $\\rho=0.12$。直观含义是“把权重从实际失败的动作搬向实际成功的动作”。该算子只作用于下一代中表现较差的一半个体， elite 保持不动。")
    lines.append("")
    lines.append("### 2.3 伪代码")
    lines.append("")
    lines.append("```text")
    lines.append("初始化 P 个策略 w_i，精英档案 M 为空")
    lines.append("for 每一轮 t:")
    lines.append("    观察上下文 s_t")
    lines.append("    用当前 elite 选择评估动作 a，得到奖励 r")
    lines.append("    让每个 w_i 选择动作 a_i，得到奖励 r_i")
    lines.append("    w_i += eta * (r_i - mean(r_j)) * phi(s_t, a_i)     # 在线修正")
    lines.append("    把高奖励经验写入 M                                  # 经验沉淀")
    lines.append("    if t % G == 0:")
    lines.append("        按累计奖励选出 elite，交叉 + 高斯变异生成下一代")
    lines.append("        对后 50% 子代用 M 做失败对比修复                # 定向进化")
    lines.append("        重置累计奖励")
    lines.append("```")
    lines.append("")
    lines.append("## 3. 基准任务与实验设置")
    lines.append("")
    lines.append("为了在无需外部 API 与大规模数据的条件下可复现地评测，项目实现了 4 个上下文老虎机任务，覆盖不同难度：")
    lines.append("")
    lines.append("| 任务 | 奖励规律 | 主要挑战 |")
    lines.append("| --- | --- | --- |")
    lines.append("| `linear` | sigmoid 线性上下文奖励 + 高斯噪声 | 需要学习上下文与动作的交互关系 |")
    lines.append("| `nonlinear` | 线性项 + 正弦非线性项 | 线性策略存在模型偏差 |")
    lines.append("| `sparse` | 仅高分动作得到 1，其余为 0（伯努利） | 稀疏反馈、探索困难 |")
    lines.append("| `nonstationary` | 第 500 轮奖励函数突然切换 | 需要快速遗忘旧经验并适应新规律 |")
    lines.append("")
    lines.append("**比较算法**：")
    lines.append("")
    lines.append("- `Random`：均匀随机选择动作；")
    lines.append("- `UCB`：经典非上下文多臂老虎机算法；")
    lines.append("- `Linear-eps`：单个线性策略 + ε-贪婪 + 奖励中心更新（每轮 1 次查询）；")
    lines.append("- `EvolutionOnly`：与 RSE 相同的种群进化框架，但去掉在线更新和失败对比修复（每轮 17 次查询）；")
    lines.append("- `RSE-onlineOnly`：RSE 去掉经验归档与修复；")
    lines.append("- `RSE-noOnline`：RSE 去掉在线奖励中心更新；")
    lines.append("- `RSE-noRepair`：RSE 去掉失败对比修复；此时归档不再被使用，因此与 `RSE-onlineOnly` 等价；")
    lines.append("- `RSE`：完整算法。")
    lines.append("")
    lines.append("**可复现性**：固定随机种子 `0..9`；每个算法在同一任务/种子下使用完全相同的上下文序列和噪声序列；结果保存在 `results/raw.csv` 与 `results/summary.csv`。运行命令：")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=src python src/run_experiments.py --seeds 10 --rounds 1000 --output results")
    lines.append("python -m unittest discover -s tests -v")
    lines.append("```")
    lines.append("")
    lines.append("## 4. 实验结果")
    lines.append("")
    lines.append("### 4.1 主比较：1000 轮平均奖励（均值 ± 标准差）")
    lines.append("")
    lines.append("| 任务 | Random | UCB | Linear-eps | EvolutionOnly | RSE |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for task in TASK_LABELS:
        row = [TASK_LABELS[task]]
        for agent in MAIN_AGENTS:
            row.append(fmt(data.get((task, agent)), "mean_reward"))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("![各任务平均奖励对比](results/reward_comparison.svg)")
    lines.append("")
    lines.append("RSE 在 4 个任务上都取得第一。相对最强基线 `EvolutionOnly` 的提升分别为：")
    lines.append("")
    for task in TASK_LABELS:
        rse = num(data.get((task, "RSE")), "mean_reward")
        evo = num(data.get((task, "EvolutionOnly")), "mean_reward")
        lines.append(f"- {TASK_LABELS[task]}：`{rse:.4f}` vs `{evo:.4f}`，提升 **+{rse-evo:.4f}**")
    lines.append("")
    lines.append("### 4.2 消融实验：每个组件贡献多少？")
    lines.append("")
    lines.append("| 任务 | EvolutionOnly | RSE-onlineOnly | RSE-noOnline | RSE-noRepair | RSE |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    ablation = ["EvolutionOnly", "RSE-onlineOnly", "RSE-noOnline", "RSE-noRepair", "RSE"]
    for task in TASK_LABELS:
        row = [TASK_LABELS[task]] + [fmt(data.get((task, agent)), "mean_reward") for agent in ablation]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("观察：")
    lines.append("")
    lines.append("1. **在线奖励中心更新是主要动力**：`RSE-onlineOnly` 相对 `EvolutionOnly` 在四任务上分别提升 +0.065、+0.065、+0.146、+0.082。")
    lines.append("2. **失败对比修复带来稳定增量**：在在线更新基础上加入修复与归档后，`RSE` 相对 `RSE-onlineOnly` 再提升 +0.010、+0.015、+0.011、+0.001。")
    lines.append("3. **只修复、不在线更新明显更弱**：`RSE-noOnline` 在稀疏任务上仅 0.5392，说明修复算子依赖在线误差信号提供有效的方向。")
    lines.append("4. 稀疏任务上 `Linear-eps` 超过 `EvolutionOnly`，说明在反馈极少时，稳定的在线学习比随机种群搜索更可靠。")
    lines.append("")
    lines.append("### 4.3 非平稳适应")
    lines.append("")
    lines.append("| 算法 | 突变前 100 轮 | 突变后 100 轮 | 性能下降 |")
    lines.append("| --- | --- | --- | --- |")
    for agent in ["Random", "UCB", "Linear-eps", "EvolutionOnly", "RSE"]:
        row = data.get(("nonstationary", agent))
        lines.append(
            f"| {agent} | {fmt(row, 'pre_shift_reward')} | "
            f"{fmt(row, 'post_shift_reward')} | {fmt(row, 'adaptation_drop')} |"
        )
    lines.append("")
    lines.append("突变后所有学习型算法都会下降，但 RSE 在突变后 100 轮仍保持最高奖励（0.6212），且总体平均奖励最高（0.7613）。")
    lines.append("")
    lines.append("### 4.4 查询成本与局限性（诚实分析）")
    lines.append("")
    lines.append("必须指出：RSE 与 `EvolutionOnly` 每轮进行 17 次环境查询（1 次评估 + 16 次种群交互），而 `Random`、`UCB`、`Linear-eps` 每轮只查询 1 次。因此“每轮平均奖励”比较的是**同等环境步数下的决策质量**，不是同等查询预算下的样本效率。")
    lines.append("")
    lines.append("若换算为每 1000 次查询的累计奖励：")
    lines.append("")
    lines.append("| 任务 | Linear-eps | EvolutionOnly | RSE |")
    lines.append("| --- | --- | --- | --- |")
    for task in TASK_LABELS:
        row = [TASK_LABELS[task]]
        for agent in ["Linear-eps", "EvolutionOnly", "RSE"]:
            row.append(fmt(data.get((task, agent)), "reward_per_1k_queries", 2))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("可以看到，按查询次数归一化后，单模型 `Linear-eps` 反而更高效。这说明 RSE 的优势来自**并行试错与定向修复带来的决策质量**，代价是更高的环境交互成本。若环境查询可并行（例如批量工具调用或模拟环境），这一代价可以显著降低。这是后续工作最重要的优化方向：自适应种群规模、只在不确定性高时扩张种群。")
    lines.append("")
    lines.append("此外，本项目使用合成上下文老虎机而非真实 LLM 任务，原因是本机没有可用 LLM API Key；因此没有与课程参考仓库的 ACE 实现做直接数值对比。算法思想与评测框架是完整的，接入真实 LLM 环境时只需替换 `ContextualBandit` 的 `reward()` 实现。")
    lines.append("")
    lines.append("## 5. 有趣的发现")
    lines.append("")
    lines.append("- **在线反馈比盲目进化重要得多**：同样是 16 个策略、17 倍查询，`EvolutionOnly` 明显落后于带在线更新的变体。这说明“进化”若没有细粒度误差信号，收敛很慢。")
    lines.append("- **修复算子不能独立工作**：`RSE-noOnline` 弱于 `RSE-onlineOnly`，说明定向修复更像是对在线学习方向的放大，而不是替代。")
    lines.append("- **稀疏奖励改变赢家**：在线单模型 `Linear-eps` 在稀疏任务上超过 `EvolutionOnly`，因为随机变异很难偶然命中稀疏正反馈。")
    lines.append("- **非平稳环境下没有免费午餐**：第 500 轮突变后，所有算法都出现明显性能下降；种群多样性有助于保持适应力，但不能消除突变代价。")
    lines.append("")
    lines.append("## 6. 结论")
    lines.append("")
    lines.append("RSE 通过“在线奖励中心更新 + 精英经验归档 + 失败对比修复”把真实环境反馈转化为定向进化压力，在 4 类基准任务上均超过了随机、UCB、线性在线学习和纯进化基线。它最核心的启示是：**自进化的价值不在于随机尝试更多次，而在于让每一次失败都明确改变下一次策略**。主要不足是查询成本较高，后续可通过自适应种群规模与并行环境交互改进。")
    lines.append("")
    lines.append("## 7. 文件结构")
    lines.append("")
    lines.append("```text")
    lines.append(".")
    lines.append("├── src/")
    lines.append("│   ├── environments.py       # 4个上下文老虎机基准 + 特征构造")
    lines.append("│   ├── agents.py             # RSE、消融变体与4个基线算法")
    lines.append("│   └── run_experiments.py    # 公共随机数评测、CSV导出")
    lines.append("├── tests/test_core.py        # 单元测试")
    lines.append("├── results/")
    lines.append("│   ├── raw.csv               # 320次独立运行明细")
    lines.append("│   ├── summary.csv           # 聚合统计（均值/标准差）")
    lines.append("│   ├── metadata.json         # 实验元数据")
    lines.append("│   └── reward_comparison.svg # 对比图")
    lines.append("├── docs/make_report.py       # 从结果生成报告与图表")
    lines.append("└── 报告.md                   # 本报告")
    lines.append("```")
    lines.append("")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", REPORT, FIGURE, "svg_bytes=", FIGURE.stat().st_size)


if __name__ == "__main__":
    main()
