"""Run the registered phase-II blind test after all branch receipts are valid."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
from threading import Barrier, Lock
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from blind_acceptance import acceptance_by_world
from blind_challenges import run_challenges
from blind_matrix import run_matrix
from blind_shells import run_shells
from inverse_id_schema import array_hash
from verify_gate_v2 import FOLDERS, RECEIPTS, ROOT, evidence_digest, protocol, require_receipt


FAMILIES = tuple(f"B{i}" for i in range(1,6))
PARTS = {"matrix":run_matrix,"challenges":run_challenges,"shells":run_shells}


def write_json(path, record):
    path.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def validate_results(result, package):
    from verify_blind_archive import audit_archive
    cfg = protocol()
    seeds = set(map(str,cfg["seeds"]))
    matrix, challenges, shells = (result[name] for name in PARTS)
    checkpoints = result["checkpoints"]
    if ([e["phase"] for e in checkpoints] != ["predictions"]*3 + ["decisions"]*3 or
            any({e["part"] for e in checkpoints if e["phase"] == p} != set(PARTS)
                for p in ("predictions","decisions"))):
        raise ValueError("modules did not seal predictions and decisions before unblinding")
    if not (set(matrix["per_seed"]) == set(challenges["seeds"]) == set(shells["seeds"]) == seeds):
        raise ValueError("incomplete seed coverage")
    if matrix["sealed_order"]["predictions"] != 25*len(seeds) or not shells["passed"] or shells["development"]:
        raise ValueError("missing formal matrix or shell result")
    if challenges["mode"] != "registered blind test":
        raise ValueError("development interventions in a test report")
    audit_archive(result,package)
    with ZipFile(package) as archive:
        if archive.testzip() is not None:
            raise ValueError("corrupt scoring archive")
        for seed, rows in matrix["per_seed"].items():
            if set(rows) != set(FAMILIES):
                raise ValueError("incomplete matrix rows")
            for source, row in rows.items():
                if set(row["scores"]) != set(FAMILIES):
                    raise ValueError(f"missing candidate in {seed}/{source}")
                with np.load(BytesIO(archive.read("matrix/"+row["truth_ref"])),allow_pickle=False) as files:
                    truth, scale = files["targets"], files["scale"]
                    mask = np.broadcast_to(files["mask"],truth.shape)
                    if len(set(files["world_ids"])) < cfg["splits"]["test"]:
                        raise ValueError("test denominator below registration")
                for candidate,path in row["prediction_refs"].items():
                    with np.load(BytesIO(archive.read("matrix/"+path)),allow_pickle=False) as files:
                        prediction = files["prediction"]
                        if array_hash(prediction) != str(files["sha256"]):
                            raise ValueError("sealed prediction bytes changed")
                    loss = np.where(mask, ((prediction-truth)/scale)**2,0.)
                    per = loss.sum(axis=(1,2))/mask.sum(axis=(1,2))
                    if not np.allclose(per,row["scores"][candidate]["trajectory_mse"],rtol=1e-12,atol=1e-14):
                        raise ValueError("matrix scores differ from the archived forecasts")
                if row["scores"][source]["nrmse"] >= cfg["statistics"]["absolute_nrmse"]:
                    raise ValueError("in-family control failed")
            challenge = challenges["seeds"][seed]
            actual = {key:challenge[key]["decisions"] for key in challenge["acceptance"]}
            if acceptance_by_world(actual,cfg["acceptance"]) != challenge["acceptance"]:
                raise ValueError("categorical verdict counts changed")
            if challenge["wrong_controls"]["wrong_schedule"]["adjusted_gap"][0] <= cfg["statistics"]["separation"]:
                raise ValueError("mismatched controls went undetected")
            if challenge["history_collision_recall"]["rate"] < cfg["acceptance"]["min_true_history_collision_recall"]:
                raise ValueError("history collisions lost")
            for task, measurements in shells["seeds"][seed].items():
                if set(measurements["shells"]) != set(shells["shells"]):
                    raise ValueError(f"{task} missing a shell arm")
                for shell in measurements["shells"].values():
                    rates = shell["decision_rate"]
                    if rates["worlds"] < cfg["splits"]["test"] or shell["false_structural_exclusions"]:
                        raise ValueError("shell denominator or structural exclusion failed")
                    if rates["rate"] < cfg["acceptance"]["min_positive_identification_rate"]:
                        raise ValueError("shell acceptance failed")
        for source in FAMILIES:
            for candidate in FAMILIES:
                per = [value for rows in matrix["per_seed"].values()
                       for value in rows[source]["scores"][candidate]["trajectory_mse"]]
                if abs(matrix["nrmse_matrix"][source][candidate] - np.sqrt(np.mean(per))) > 1e-10:
                    raise ValueError("pooled matrix differs from the three seeds")


def engineering_guide(result):
    matrix = result["matrix"]["nrmse_matrix"]
    ch = result["challenges"]["seeds"]
    p10 = json.loads((ROOT/FOLDERS["P10"]/"metrics.json").read_text(encoding="utf-8"))["seed_results"]
    rows = ["# 二期方程与观测接口判决指南","",
            "## 盲测矩阵","",
            "每个格子是三个种子、每种子 32 个新世界的八步开环 NRMSE。五个候选共享同一行的两点预热、动作和查询。行标签在封存判词后解封。","",
            "| 来源 / 候选 | B1 | B2 | B3 | B4 | B5 |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in FAMILIES:
        rows.append("| "+name+" | "+" | ".join(f"{matrix[name][other]:.5f}" for other in FAMILIES)+" |")
    rows += ["", "每行只用预测误差比较五个拟合器。完整机制判定另需覆盖整个子族的干预矛盾。矩阵中出现多个低误差候选时，保留全部有依据的解释。每行配对区间、拟合参数、成本及下一项干预见[完整结果](equations/mismatch_metrics.json)。逐轨迹预测及重评分数据见[封存档案](equations/mismatch_predictions.zip)。",
             "", "## 干预判词与观测等价","",
             "| 盲测干预 | 正确结果 | 命中 / 独立世界 |","| --- | --- | ---: |"]
    for key,label,verdict in [("parity","固定守卫侧的三位奇偶校验","唯一识别 B3"),
                              ("twins","相同标量观测的滞后递推与伴随系统","B1、B5 观测等价"),
                              ("hidden_initial","隐藏初态的共同前缀","证据不足"),
                              ("rare_trigger","始终未触发的写入","证据不足"),
                              ("smooth_guard","粗网格上的高斜率平滑门与硬阈值","证据不足"),
                              ("hybrid","分时段的非线性局部更新与稠密更新","混合"),
                              ("outside","单侧二次剂量响应及多坐标同时改变","库外")]:
        counts = [s["acceptance"][key] for s in ch.values()]
        rows.append(f"| {label} | {verdict} | {sum(c['successes'] for c in counts)} / {sum(c['worlds'] for c in counts)} |")
    rows += ["", "奇偶干预在相同旧态和守卫侧保留非零四格交互。对标量递推，将当期和上一期组成二维状态即可逐步耦合 B1 与 B5 的输出。若要区分其物理实现，需要对内部寄存器做独立测量或写入。粗网格守卫须缩小夹逼间距并校准噪声。未覆盖的稀有写入须补齐配对触发。", "",
             "## 观测前端、计算成本与真实模型","",
             "原始、在线校正和离线真对齐三条基线分别计分。逆序播报要有当时可见的规划线索，因子解码要有覆盖位置与足够的匹配干预。遇到不可恢复的遮挡，保留缺失标记并报告未知。真历史分叉要求在相同当前读出和操作下改变早期事件，再用较长公开窗口复核不同后继。各外壳相对真对齐的逐世界损失见结果文件的 `shells`。",""]
    net = [s["sparse"]["512"] for s in p10.values()]
    shells_by_seed = result["shells"]["seeds"]
    rows += ["| 外壳 | 正确判词 / 配对世界数 | 在线减真对齐的最大 NRMSE 差 |",
             "| --- | ---: | ---: |"]
    for name in result["shells"]["shells"]:
        groups = [group["shells"][name] for seed in shells_by_seed.values() for group in seed.values()]
        numer = sum(r["decision_rate"]["successes"] for r in groups)
        denom = sum(r["decision_rate"]["worlds"] for r in groups)
        worst = max(g["point"] for r in groups for g in r["online_minus_oracle"].values())
        rows.append(f"| {name} | {numer} / {denom} | {worst:.5f} |")
    rows.append("")
    rows.append(f"512 节点稀疏族的摊销净节省，相对全图为 {min(r['net_vs_full'] for r in net):.2%}–{max(r['net_vs_full'] for r in net):.2%}，相对仅重算查询祖先为 {min(r['net_vs_query_ancestors'] for r in net):.2%}–{max(r['net_vs_query_ancestors'] for r in net):.2%}。密链和昂贵索引会使收益转负。")
    rows += ["","真实模型实验须先固定读出、可写坐标、输入历史和控制预算，随机化同一底层实例的外壳并整组留出。做等剂量假交换，分开检验目标翻转、非目标保持及预测窗口稳定性。只有干预响应、读写覆盖和负对照同时支持时，才将合成基准上的机制判词用于真实写回实验。", ""]
    return "\n".join(rows)


def main():
    cfg = protocol()
    for task in ("P7", *FOLDERS):
        require_receipt(task)
    run_id = os.environ.get("RESYMBOL_RUN_ID") or uuid.uuid4().hex
    work = RECEIPTS/"runs"/run_id
    work.mkdir(parents=True,exist_ok=False)
    candidates = {f"B{i}":ROOT/FOLDERS[f"P{i+10}"]/"inverse_id.py" for i in range(1,6)}
    candidate_hashes = {k:evidence_digest(p) for k,p in candidates.items()}
    prerequisite_ids = {task:require_id(task) for task in ("P7",*FOLDERS)}
    checkpoints, lock = [], Lock()
    barriers = {phase:Barrier(len(PARTS)) for phase in ("predictions","decisions")}

    def execute(part, function):
        def checkpoint(phase):
            with lock:
                if candidate_hashes != {k:evidence_digest(p) for k,p in candidates.items()}:
                    raise RuntimeError("candidate library changed while a blind experiment was running")
                own = [event["phase"] for event in checkpoints if event["part"] == part]
                if [*own,phase] != ["predictions","decisions"][:len(own)+1]:
                    raise ValueError(f"invalid {part} checkpoint {phase}")
                checkpoints.append({"part":part,"phase":phase,"monotonic_ns":time.monotonic_ns()})
                print(f"{part} sealed {phase}",flush=True)
            barriers[phase].wait()
        folder = work/part
        folder.mkdir()
        try:
            output = function({**cfg,"_checkpoint":checkpoint},candidates,folder)
            if [e["phase"] for e in checkpoints if e["part"] == part] != ["predictions","decisions"]:
                raise RuntimeError(f"{part} returned without both seals")
            return output
        except BaseException as exc:
            print(f"{part} failed: {exc!r}",flush=True)
            for gate in barriers.values():
                gate.abort()
            raise

    with ThreadPoolExecutor(max_workers=len(PARTS)) as pool:
        results = {}
        jobs = {pool.submit(execute,k,v):k for k,v in PARTS.items()}
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
    report = {**results,"checkpoints":checkpoints,"run_id":run_id,"schema_version":cfg["schema_version"],
              "protocol_hash":evidence_digest(ROOT/"core/blind_protocol.json"),
              "branch_receipts":prerequisite_ids,"candidate_sha256":candidate_hashes,
              "forecast_archive":"mismatch_predictions.zip"}
    package = work/"mismatch_predictions.zip"
    with ZipFile(package,"w",compression=ZIP_DEFLATED,compresslevel=1) as output:
        for name in PARTS:
            for path in sorted((work/name).rglob("*")):
                if path.is_file():
                    output.write(path,path.relative_to(work).as_posix())
    validate_results(report,package)
    report["archive_sha256"] = evidence_digest(package)
    dest = ROOT/"equations"
    guide = work/"equations_and_interface_guide.md"
    guide.write_text(engineering_guide(report),encoding="utf-8")
    write_json(work/"mismatch_metrics.json",report)
    package.replace(dest/package.name)
    guide.replace(ROOT/guide.name)
    (work/"mismatch_metrics.json").replace(dest/"mismatch_metrics.json")
    print(f"P16 verified 25 cells and all registered interventions ({run_id})",flush=True)


def require_id(task):
    return json.loads((RECEIPTS/f"{task}.json").read_text(encoding="utf-8"))["run_id"]


if __name__ == "__main__":
    main()
