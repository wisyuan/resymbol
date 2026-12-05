"""Render one figure directly from the sealed synthetic Phase III confirmation archives."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
PHASE = HERE.parent
BRANCH = PHASE / "branch_results" / "confirmation"
CONTROLS = PHASE / "controls" / "test"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_sha(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Archive digest no longer matches for {path.name}")


def paired_slope(path, dose):
    response = path[:, 1].astype(float) - path[:, 0].astype(float)
    return response / (2 * dose[:, None, None])


def data():
    result = load_json(BRANCH / "results.json")["items"]
    prediction_seal = load_json(BRANCH / "forecast_lock.json")
    answer_seal = load_json(BRANCH / "answer_lock.json")
    verify_sha(BRANCH / "forecast_lock.json", answer_seal["forecast_lock_sha256"])
    for key in ("7_B5_2", "8_B2_20"):
        for label, seal in (("forecast", prediction_seal), ("answers", answer_seal)):
            item = f"{key}_{label}.npz"
            verify_sha(BRANCH / item, seal["files"][item])

    reveal = load_json(CONTROLS / "source_reveal.json")
    verify_sha(CONTROLS / "decision_lock.json", reveal["decision_lock"])
    anonymous = load_json(CONTROLS / "decision_lock.json")
    controls = {reveal["cases"][key.split("/")[0]] + "/" + key.split("/")[1]: row
                for key, row in anonymous.items()}
    if controls != load_json(CONTROLS / "scores.json"):
        raise ValueError("Revealed decisions differ from the blind record")
    with (np.load(BRANCH / "8_B2_20_forecast.npz") as pred,
          np.load(BRANCH / "8_B2_20_answers.npz") as ans):
        measured = paired_slope(ans["truth"], pred["dose"])
        predicted = paired_slope(pred["public"], pred["dose"])
        field = result["8_B2_20"]["metrics"]["labelled_pulse_response_nrmse"]
        np.testing.assert_allclose(np.sqrt(np.mean(((predicted-measured)/pred["scale"])**2)), field["value"])
        # The first world is also the example designated in the archived report.
        world = result["8_B2_20"]["details"]["labelled_response_example"]["world_index"]
        field_map = measured[world]
        field_error = predicted[world] - field_map
        position = int(pred["pos"][world])
    with (np.load(BRANCH / "7_B5_2_forecast.npz") as pred,
          np.load(BRANCH / "7_B5_2_answers.npz") as ans):
        lag = paired_slope(ans["truth"], pred["dose"]).mean(axis=0).ravel()
        companion_difference = np.max(ans["companion_clean_max"])
    np.testing.assert_allclose(lag, result["7_B5_2"]["details"]["measured_lag_response"])
    return controls, position, field_map, field_error, field, lag, companion_difference


def plot():
    # Keep Matplotlib's machine-specific cache out of the research archive.
    with tempfile.TemporaryDirectory(dir=HERE) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Rectangle

        fonts = {f.name for f in font_manager.fontManager.ttflist}
        choices = ("Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "SimHei")
        family = next((name for name in choices if name in fonts), "DejaVu Sans")
        zh = family != "DejaVu Sans"
        def tr(cn, en):
            return cn if zh else en
        plt.rcParams.update({"font.family": family, "font.size": 10.5, "axes.unicode_minus": False,
                             "axes.labelcolor": "#24384a", "text.color": "#192d3e",
                             "xtick.color": "#3e5260", "ytick.color": "#3e5260"})
        controls, pos, response, error, field, lag, twin_error = data()
        fig = plt.figure(figsize=(12.5, 8.8), facecolor="white", layout=None)
        fig.text(.055, .942, tr("动力学识别需要观察哪些量？", "Which observations identify the tested dynamics?"),
                 fontsize=22, fontweight="bold")
        fig.text(.055, .908, tr("三期合成模拟 · 独立确认世界 · 每个世界预测未来 8 步",
                                 "Phase III synthetic simulations  •  Independent confirmation worlds  •  Eight-step forecasts"),
                 fontsize=11, color="#526675")
        fig.text(.055, .845, tr("A   各干预权限下的最小已验证视图", "A   Smallest verified view by intervention"),
                 fontsize=14, fontweight="bold")
        fig.text(.58, .845, tr("B   同一历史脉冲的两种表示", "B   Two representations of one lag impulse"),
                 fontsize=14, fontweight="bold")

        categories = {"O":(tr("公开", "Public"), "#cee6ff"),
                      "V_a":(tr("局部 a", "Block a"), "#bce6d8"),
                      "F":(tr("全三块", "All three"), "#f8d5a7"),
                      "":(tr("未决", "Unresolved"), "#edf0f2")}
        matrix = fig.add_axes([.185, .585, .335, .198])
        matrix.set_xlim(0,3)
        matrix.set_ylim(5,0)
        kinds = ("public_probe", "local", "shares", "exchange_gate", "unexcited")
        for j,kind in enumerate(kinds):
            for i,policy in enumerate(("I0","I1","I2")):
                views = controls[f"{kind}/{policy}"]["minimum_verified_views"]
                text, color = categories[views[0] if views else ""]
                matrix.add_patch(Rectangle((i,j),1,1,facecolor=color,edgecolor="white",linewidth=2.5))
                matrix.text(i+.5,j+.5,text,ha="center",va="center",fontsize=10.5)
        matrix.set_xticks(np.arange(3)+.5, [tr("已有动作","Existing"), tr("加公开探针","Public probe"), tr("加状态交换","State swap")])
        matrix.xaxis.tick_top()
        matrix.set_yticks(np.arange(5)+.5,[tr("公开探针","Visible probe"),tr("单块携带状态","One informative block"),
                                            tr("异或份额","XOR shares"),tr("交换触发守卫","Swap-activated guard"),
                                            tr("未激励规则","Dormant rule")])
        matrix.tick_params(length=0,pad=6,labelsize=9.5)
        for spine in matrix.spines.values():
            spine.set_visible(False)
        fig.text(.055, .548, tr("每个构造 2,048 个世界，各列使用同一批配对世界。",
                                "Each column uses the same 2,048 matched worlds per fixture."),color="#526675",fontsize=9.5)
        fig.text(.055, .519, tr("“全三块”限于登记分块。删除任一块后，两种规则的可见轨迹同律。",
                                "All-three necessity is relative to registered deletions with equal transcript laws."),color="#526675",fontsize=9.5)

        line = fig.add_axes([.641,.625,.30,.17])
        steps = np.arange(1, len(lag)+1)
        # Unit perturbation of previous scalar, current scalar held fixed.
        state = np.array([0.,1.])
        twin = []
        for _ in steps:
            state = np.array([[.8,-.15],[1.,0.]]) @ state
            twin.append(state[0])
        line.axhline(0,lw=.65,color="#8796a0")
        line.plot(steps,twin,color="#1b67a0",lw=2.3,label=tr("B1 伴随态解","B1 companion solution"))
        line.scatter(steps,lag,facecolors="white",edgecolors="#a95426",lw=1.8,s=38,
                     label=tr("B5 测量均值","B5 measured mean"),zorder=3)
        line.set(xlim=(.75,8.25),ylim=(-.17,.015),xticks=steps,yticks=[-.15,-.10,-.05,0])
        line.set_xlabel(tr("后续步数","Future step"),labelpad=1)
        line.set_ylabel(tr("单位滞后响应","Response per unit lag"))
        line.grid(axis="y",color="#e4e8ea",lw=.65)
        line.spines[["top","right"]].set_visible(False)
        line.legend(loc="lower right",frameon=False,fontsize=9)
        fig.text(.58,.548,tr(f"1,536 个世界中，无噪孪生轨迹最大差 {twin_error:.2e}。", 
                             f"Largest clean twin discrepancy in 1,536 worlds: {twin_error:.2e}."),color="#526675",fontsize=9.5)
        fig.text(.58,.519,tr("状态、读出和干预可对应时，两种表示观测等价。", 
                             "Equivalent for corresponding states, readouts and interventions."),color="#526675",fontsize=9.5)

        fig.text(.055,.442,tr("C   B2 在留出规模上的公开脉冲响应", "C   Public B2 pulse response at a held-out size"),
                 fontsize=14,fontweight="bold")
        fig.text(.055,.407,tr(f"20 格，第一个确认世界，初始扰动位于坐标 {pos}（从 0 计）。",
                             f"20 sites, first confirmation world. The pulse starts at coordinate {pos} (zero-based)."),
                 color="#526675",fontsize=10.5)
        cmap = LinearSegmentedColormap.from_list("response",["#b46633","#f7f8f8","#215e87"])
        def raster(left, array, title, limit, unit):
            ax = fig.add_axes([left,.175,.388,.16])
            ax.set_title(title,loc="left",fontsize=11,pad=7)
            im = ax.imshow(array,interpolation="none",cmap=cmap,aspect="auto",vmin=-limit,vmax=limit,
                           extent=(-.5,19.5,8.5,.5))
            ax.set_xticks([0,4,8,12,16,19])
            ax.set_yticks([1,2,4,6,8])
            ax.set(xlabel=tr("带标签的场坐标","Labelled field coordinate"),ylabel=tr("后续步数","Future step"))
            ax.tick_params(length=2,labelsize=9)
            cax = fig.add_axes([left+.395,.175,.009,.16])
            bar = fig.colorbar(im,cax=cax,ticks=[-limit,0,limit])
            bar.ax.tick_params(labelsize=8,length=2)
            bar.ax.set_title(unit,fontsize=9,loc="left",pad=9)
        raster(.083,response,tr("实测有符号响应","Measured signed response"),.8,"")
        raster(.558,error*1e4,tr("公开预测减实测响应","Public forecast minus measurement"),
               float(np.ceil(np.max(np.abs(error))*1e4)),r"$\times 10^{-4}$")
        value = field["value"]
        lo,hi = field["ci"]
        fig.text(.055,.072,tr(f"全体 1,536 个世界的带标签脉冲图 NRMSE 为 {value:.6f}，同时区间 [{lo:.6f}, {hi:.6f}]。",
                             f"Labelled pulse-map NRMSE across all 1,536 worlds: {value:.6f}, simultaneous interval [{lo:.6f}, {hi:.6f}]."),
                 fontsize=10.5,color="#24384a")
        fig.savefig(HERE/"identification_evidence.png",dpi=180,facecolor="white",metadata={"Software":"Matplotlib"})
        plt.close(fig)


if __name__=="__main__":
    plot()
