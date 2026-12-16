"""Export research figures from measured CSVs, using matplotlib."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def method_colors(order, selected):
    return ["#344a3d" if method == selected else "#969b9e" for method in order]


def plot_cv_comparison(summary, selected):
    """Draw validation macro-F1 from the experiment table."""
    fig, ax = plt.subplots(figsize=(8.2,4.5))
    order = summary.method.tolist()
    colors = method_colors(order, selected)
    ax.barh(order,summary.macro_f1_mean,xerr=summary.macro_f1_std,color=colors,capsize=3)
    for i,r in summary.reset_index(drop=True).iterrows():
        ax.text(r.macro_f1_mean+r.macro_f1_std+.012,i,f"{r.macro_f1_mean*100:.2f}% ± {r.macro_f1_std*100:.2f}",va="center",fontsize=9)
    ax.set_xlim(0,1);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Macro-F1; error bars = SD across 10 validation folds (not independent)")
    ax.set_title("Pruning methods: repeated development validation")
    return fig


def plot_holdout_and_size(test, order, selected):
    """Draw holdout metrics and tree sizes from the same runs."""
    test = test.set_index("method")
    colors = method_colors(order, selected)
    fig, axes=plt.subplots(1,2,figsize=(9.5,4.1))
    x=np.arange(len(order))
    for j,(metric,label,color) in enumerate([("accuracy","Accuracy","#424b52"),("macro_f1","Macro-F1","#91a49a"),("macro_roc_auc_ovr","Macro ROC-AUC","#c4c9c7")]):
        axes[0].bar(x+(j-1)*.25,test.loc[order,metric],.25,label=label,color=color)
    axes[0].set_xticks(x,order,rotation=40,ha="right");axes[0].set_ylim(0,1)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].legend(fontsize=8)
    axes[0].set_title(f"Historical holdout: {int(test.loc[selected, 'n'])} recipes")
    axes[1].barh(order,test.loc[order,"nodes"],color=colors);axes[1].invert_yaxis()
    for i,m in enumerate(order):axes[1].text(test.loc[m,"nodes"]+2,i,str(int(test.loc[m,"nodes"])),va="center")
    axes[1].set_xlim(0,test.nodes.max()*1.2);axes[1].set_xlabel("Number of nodes");axes[1].set_title("Final model complexity")
    return fig


def plot_selected_confusion(matrix, selected):
    """Draw each observed cell count with the provided class labels."""
    fig,ax=plt.subplots(figsize=(6.2,4.9));im=ax.imshow(matrix,cmap="Greys",vmin=0,vmax=matrix.to_numpy().max())
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            value=int(matrix.iloc[i,j]);ax.text(j,i,str(value),ha="center",va="center",color="white" if value>im.norm.vmax*.55 else "black",fontsize=13)
    ax.set_xticks(range(len(matrix.columns)),matrix.columns,rotation=25,ha="right");ax.set_yticks(range(len(matrix.index)),matrix.index)
    ax.set_xlabel("Predicted class");ax.set_ylabel("True class");ax.set_title(f"{selected}: holdout confusion matrix")
    fig.colorbar(im, ax=ax, label="Recipe count")
    return fig


def plot_selected_roc(curves, aucs, selected):
    """Draw one-vs-rest points and display the measured AUC per class."""
    fig,ax=plt.subplots(figsize=(6.6,4.8))
    for label,group in curves.loc[curves.model.eq(selected)].groupby("class",sort=False):
        area=aucs.loc[aucs.model.eq(selected)&aucs["class"].eq(label),"roc_auc_ovr"].iloc[0]
        ax.plot(group.fpr,group.tpr,label=f"{label}: {area:.4f}")
    ax.plot([0,1],[0,1],"--",color="gray",linewidth=1);ax.set(xlim=(0,1),ylim=(0,1.03),xlabel="False positive rate",ylabel="True positive rate",title=f"{selected}: one-vs-rest ROC")
    ax.legend(loc="lower right", fontsize=9)
    return fig


def plot_paired_uncertainty(pair, repetitions=2000):
    """Draw the observed differences and bounds from paired resampling."""
    fig,ax=plt.subplots(figsize=(7.4,2.8))
    for i,(key,label) in enumerate([("accuracy","Accuracy"),("macro_f1","Macro-F1")]):
        value=100*pair['delta_'+key];lo,hi=np.array(pair['delta_'+key+'_95ci'])*100
        ax.errorbar(value,i,xerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt="o",color="black",capsize=6)
        ax.text(hi+.025,i,f"{value:+.3f} pp  [{lo:+.3f}, {hi:+.3f}]",va="center",fontsize=9)
    ax.axvline(0,color="gray",linestyle="--");ax.set_yticks([0,1],["Accuracy","Macro-F1"])
    ax.margins(x=.35);ax.set_ylim(-.5,1.5);ax.set_xlabel("Selected minus unpruned; percentage points")
    ax.set_title(f"Paired stratified bootstrap: 95% intervals, {repetitions:,} resamples")
    return fig


def build_study_plots(root):
    """Export the same figures used in the notebook for file-based review."""
    out = Path(root) / "outputs/pruning_study"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(out / "cv_summary.csv")
    test = pd.read_csv(out / "test_metrics.csv")
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    selected = decision["selected_method"]
    slug = selected.lower().replace("-", "_")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 180}):
        plots = {
            "cv_comparison": plot_cv_comparison(summary, selected),
            "holdout_and_size": plot_holdout_and_size(test, summary.method.tolist(), selected),
            "selected_confusion": plot_selected_confusion(pd.read_csv(out / f"confusion_{slug}.csv", index_col=0), selected),
            "selected_roc": plot_selected_roc(pd.read_csv(out / "roc_thresholds_and_areas.csv"),
                                              pd.read_csv(out / "roc_auc_per_class.csv"), selected),
            "paired_uncertainty": plot_paired_uncertainty(decision["paired_uncertainty"]),
        }
        for name, fig in plots.items():
            fig.tight_layout()
            fig.savefig(figures / f"{name}.png", bbox_inches="tight")
            fig.savefig(figures / f"{name}.svg", bbox_inches="tight")
            plt.close(fig)
    return figures


if __name__=="__main__":
    print(build_study_plots(Path(__file__).resolve().parents[1]))
