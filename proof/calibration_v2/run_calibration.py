"""Generate fresh Phase II dual-channel experiments and the five-profile comparison."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import uuid

from dual_channel import EVENTS, ROOT, d, measure
from verify_separability import AXES, load_profiles, negative_controls, separated_axes


HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT / "core" / "blind_protocol.json"
UPGRADED = ("B1", "B3", "B4")


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def regime_list(profile):
    return [profile[axis]["regime"] for axis in AXES]


def axis_list(axes):
    return "、".join(a.upper() for a in axes) or "无"


def experiment(branch, protocol, meta, out):
    runs = [measure(branch, seed, protocol) for seed in protocol["seeds"]]
    payload = {**runs[0], **meta, "anchor_seed": 42, "seed_list": protocol["seeds"],
               "other_seeds": runs[1:]}
    write_json(out / branch / "metrics.json", payload)
    lines = [
        f"# {branch} 双通道前向校准", "",
        "每个种子的训练、开发、测试组各含 256、64、32 个独立抽样的世界。"
        "前向函数输入当前状态、初始历史记录、规则位、目标位置和操作。"
        "七种操作各有以最小二乘拟合的输出头，共享两个信息通道和固定的 tanh 隐层。"
        "教师只生成监督或参照答案。训练使用有界测量噪声，各干预在相同冻结权重上进行。",
        "", "D1 对八步未见组合按模型自身预测开环，使用一期相同的增长分类。"
        "另给按训练尺度归一化的含噪滚动误差、保持初态预测的对照及 95% 配对区间。"
        "每次按世界整组重采样。D2 扫描 80 个剂量，D3 使用 2、4、8 个实体。"
        "D4 以地址为干预目标，统计非目标响应占比。", "",
        "| 种子 | D1 | D2 | D3 | D4 | D5 | D6 | 滚动 NRMSE | 保持初态减拟合的 NRMSE 差及 95% 区间 |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for record in runs:
        stats = record["measurements"]["noisy_rollout"]
        diff = stats["persistence_nrmse"] - stats["nrmse"]
        lo, hi = stats["persistence_minus_fitted_ci95"]
        lines.append("| " + " | ".join([str(record["seed"]), *regime_list(record),
                     f'{stats["nrmse"]:.6f}', f"{diff:.4f} [{lo:.4f}, {hi:.4f}]"]) + " |")
    lines += [
        "", "前瞻修订共用旧检查点，分别在检查点继续和在同一初态按新规则重启。"
        "追溯修订要求从记录中恢复按新规则修正的状态。D6 记录当前状态查询的截断损失和冲突选择。"
        "交叉写入还须在历史查询和普通转移、追溯修订上同时恢复应变与保持的坐标。"
        "每个种子用 0.06 的逐坐标最大偏差判定匹配。", "",
        "| 种子 | 继续/重启 | 前瞻相对漂移 | 追溯命中率 | 换状态/换历史 | D6 截断下降/随状态率 | 历史查询完整/截断/打乱 | 假交换最大变动 |",
        "| --- | --- | ---: | ---: | --- | --- | --- | ---: |",
    ]
    for r in runs:
        m, d5, d6 = r["measurements"], r["d5"], r["d6"]
        paired = m["paired_accuracy"]
        lines.append(f'| {r["seed"]} | {d5["continue_acc"]:.3f}/{d5["restart_acc"]:.3f} | '
                     f'{m["prospective_drift_relative"]:.6f} | {paired["retrospective"]:.3f} | '
                     f'{paired["state_swap"]:.3f}/{paired["history_swap"]:.3f} | '
                     f'{d6["truncation_drop"]:.3f}/{d6["state_dominance"]:.3f} | '
                     f'{m["recall_acc"]:.3f}/{m["recall_truncated_acc"]:.3f}/{m["shuffled_target_acc"]:.3f} | '
                     f'{m["sham_max_change"]:.1g} |')
    eff = runs[0]["efficiency"]
    lines += ["", f'每步估计神经与显式转移运算量分别为 {eff["neural_flops_proxy"]} 与 '
              f'{eff["decoupled_flops_proxy"]}，两套状态表示的字节数分别为 '
              f'{eff["neural_state_bytes"]} 与 {eff["decoupled_state_bytes"]}。'
              "运算代理统计线性层乘加与激活；精确成本取决于实现。"]
    if branch == "B4":
        lines += ["", "固定 sigmoid 陡度为 400，同次测量比较硬阈值和光滑门。"
                  "从两侧各距 0.2 的探针对开始，共缩半十一轮。估计门中心只使用有噪训练扫描。"
                  "按 0.0002 的绝对输出容差，初始剂量保留两个候选，结论为 inconclusive；"
                  "最细剂量排除本次固定陡度的光滑门。",
                  "", "| 种子 | 粗网格光滑门跳比 | 最细硬阈值两侧差 | 最细光滑门两侧差 |",
                  "| --- | ---: | ---: | ---: |"]
        for r in runs:
            m = r["measurements"]
            lines.append(f'| {r["seed"]} | {m["smooth_gate_jump_ratio"]:.3f} | '
                         f'{m["hard_contrasts"][-1]:.5f} | {m["smooth_contrasts"][-1]:.5f} |')
    lines += ["", "完整样本计数、各操作开发误差、逐世界滚动损失、每步误差和分支对照保存在同目录 metrics.json。"]
    (out / branch / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def compare(upgrades, meta):
    frozen = load_profiles()
    profiles = {**frozen, **upgrades}
    rows = {}
    for left, right in combinations(sorted(profiles), 2):
        old = separated_axes(frozen[left], frozen[right])
        new = separated_axes(profiles[left], profiles[right])
        rows[f"{left}/{right}"] = dict(count=len(new), old_count=len(old), axes=new, old_axes=old,
                                       lost=sorted(old.keys()-new.keys()),
                                       gained=sorted(new.keys()-old.keys()))
    negative_controls(profiles["B1"])
    profile_view = {b: dict(source="dual_channel" if b in UPGRADED else "frozen",
                            regimes=regime_list(r), efficiency=r["efficiency"],
                            metrics={axis:r[axis] for axis in AXES}) for b,r in sorted(profiles.items())}
    return dict(**meta, seed=42, phase_one_commit="0b57d1b", profiles=profile_view, pairs=rows,
                pairs_at_least_two=sum(row["count"] >= 2 for row in rows.values()),
                pairs_tested=len(rows))


def write_matrix(matrix, out):
    write_json(out / "separability.json", matrix)
    lines = ["# 双通道校准与一期五族比较", "",
             "比较锚点为种子 42。B1、B3、B4 使用新训练的双通道前向函数，B2、B5 使用冻结的一期记录。"
             "下表每轴最多计一次；不同修订语义的 D5 不作分离证据。匹配 D4 定量差沿用一期的 0.30 门槛。",
             "", "| 分支 | D1 | D2 | D3 | D4 | D5 | D6 | 神经/显式运算代理 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for branch, row in matrix["profiles"].items():
        eff = row["efficiency"]
        lines.append("| " + " | ".join([branch, *row["regimes"],
            f'{eff["neural_flops_proxy"]}/{eff["decoupled_flops_proxy"]}']) + " |")
    lines += ["", "| 分支对 | 一期轴数 | 新轴数 | 新分离轴 | 消失 | 新增 |",
              "| --- | ---: | ---: | --- | --- | --- |"]
    for pair, row in matrix["pairs"].items():
        lines.append(f'| {pair} | {row["old_count"]} | {row["count"]} | {axis_list(row["axes"])} | '
                     f'{axis_list(row["lost"])} | {axis_list(row["gained"])} |')
    lines += ["", f'本次 {matrix["pairs_at_least_two"]}/{matrix["pairs_tested"]} 对达到至少两个分离轴。'
              "一期的分离结果只用于对照。B4 的 D1 在三次独立拟合中跨越不同增长区间。"
              "其低噪绝对误差很小，但一期判据使用第一步和末步的相对增长。"
              "可复核三个种子的 rollout_rmse 序列，检查首末误差与增长判据。"
              "这一敏感性限制了单次 D1 的可推广性。D3 的饱和结论也限于此次固定潜在维数的传感器设计。",
              "", "各分支实验分别见 [B1](B1/summary.md)、[B3](B3/summary.md) 和 [B4](B4/summary.md)。"
              "B2、B5 仅有种子 42 的一期记录，因此十对的横向计数也限于该种子。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(out, branches, meta, seeds):
    records = {}
    for branch in branches:
        record = json.loads((out / branch / "metrics.json").read_text(encoding="utf-8"))
        assert all(record[key] == value for key, value in meta.items())
        runs = [record, *record["other_seeds"]]
        assert [r["seed"] for r in runs] == seeds
        for r in runs:
            d.validate_metrics_schema(r)
            m = r["measurements"]
            assert r["branch_id"] == branch and m["events"] == list(EVENTS)
            assert min(m["paired_accuracy"].values()) >= .95 and m["sham_max_change"] == 0
            assert len({group["sha256"] for group in r["split_summary"].values()}) == 3
            assert m["recall_acc"] - m["shuffled_target_acc"] >= .5
            assert m["noisy_rollout"]["world_count"] == r["split_summary"]["test"]["worlds"]
            if branch == "B4":
                assert m["compatible"][0] == ["hard","sigmoid"] and m["compatible"][-1] == ["hard"]
        records[branch] = record
    if len(branches) == 3:
        saved = json.loads((out / "separability.json").read_text(encoding="utf-8"))
        assert saved == compare(records, meta) and saved["pairs_tested"] == 10


def main(branch=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=HERE)
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    protocol_text = PROTOCOL.read_text(encoding="utf-8")
    protocol = json.loads(protocol_text)
    meta = dict(run_id=args.run_id or str(uuid.uuid4()), schema_version=protocol["schema_version"],
                protocol_hash=hashlib.sha256(protocol_text.encode("utf-8")).hexdigest())
    branches = (branch,) if branch else UPGRADED
    records = {b: experiment(b, protocol, meta, args.output_dir) for b in branches}
    if not branch:
        write_matrix(compare(records, meta), args.output_dir)
    verify(args.output_dir, branches, meta, protocol["seeds"])
    print(f"PASS calibration {','.join(branches)}; run={meta['run_id']}; output={args.output_dir}")


if __name__ == "__main__":
    main()
