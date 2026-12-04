#!/usr/bin/env python3
"""Generate the five reported DUR QA figures from recorded experimental results."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, PercentFormatter
import numpy as np

COLORS = {'Kanana': '#365D8D', 'Qwen': '#C7853C'}
MODELS = ('Kanana', 'Qwen')
MARKERS = {8: 'o', 16: 's', 32: 'D'}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 11,
    'axes.titlesize': 11, 'axes.titleweight': 'medium', 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.edgecolor': '#444444', 'axes.linewidth': .8,
    'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 10,
    'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'savefig.dpi': 300, 'axes.axisbelow': True,
})


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#d9dde3', linewidth=.6, alpha=.8)
    ax.tick_params(length=3, width=.7)


def save(fig, out, filename):
    fig.savefig(out / filename, dpi=300)
    plt.close(fig)


def model_legend(fig, **kwargs):
    handles = [Line2D([0], [0], color=COLORS[m], lw=6, label=m) for m in MODELS]
    fig.legend(handles=handles, ncol=2, loc='upper center', **kwargs)


def read_baseline_csv(path):
    """Read existing server evaluation results, not the training dataset."""
    categories = {'C1':'DDI', 'C2':'Age', 'C3':'Pregnancy', 'C4':'Other'}
    models = {'kakaocorp/kanana-2-3b-instruct':'Kanana', 'Qwen/Qwen3.5-2B':'Qwen'}
    with path.open(encoding='utf-8-sig', newline='') as f:
        return [dict(model=models[r['model']], category=categories[r['category_key']],
                     n=int(r['n']), rouge_l=float(r['rouge_l']),
                     bertscore=float(r['bertscore_f1']), faithfulness=float(r['faithfulness']),
                     faithfulness_n=int(r['faithfulness_n']),
                     deferral_success=int(float(r['deferral_success_n'])),
                     deferral_n=int(r['deferral_scored_n'])) for r in csv.DictReader(f)]


def baseline(data, out):
    rows = data['baseline_by_category']
    cats = ['DDI', 'Age', 'Pregnancy', 'Other']
    x = np.arange(len(cats))
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.0))
    panels = [('rouge_l', 'ROUGE-L F1', .12, .03),
              ('bertscore', 'BERTScore F1', 1.0, .25),
              ('faithfulness', 'Faithfulness', 1.0, .25),
              ('deferral', 'Deferral success rate', 1.0, .25)]
    for ax, (metric, title, top, step), letter in zip(axs.flat, panels, 'abcd'):
        for i, model in enumerate(MODELS):
            rs = [next(r for r in rows if r['model'] == model and r['category'] == c) for c in cats]
            vals = [r['deferral_success'] / r['deferral_n'] if metric == 'deferral' else r[metric] for r in rs]
            bars = ax.bar(x + (i - .5) * .34, vals, width=.30, color=COLORS[model])
            for b, v, r in zip(bars, vals, rs):
                label = f"{r['deferral_success']}/{r['deferral_n']}" if metric == 'deferral' else f'{v:.3f}'
                ax.annotate(label, (b.get_x() + b.get_width()/2, v), xytext=(0, 3),
                            textcoords='offset points', ha='center', va='bottom', fontsize=8.3)
        ax.set_title(f'({letter})  {title}', loc='left', pad=8)
        ax.set_xticks(x, cats)
        ax.set_ylim(0, top * 1.13)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        if metric == 'deferral': ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else: ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        grid(ax)
    model_legend(fig, bbox_to_anchor=(.5,.985))
    fig.subplots_adjust(top=.89, bottom=.08, left=.075, right=.985, hspace=.41, wspace=.27)
    save(fig, out, 'fig01_validation_baseline.png')


def paired(data, out):
    rows = data['paired_faithfulness']
    fig, ax = plt.subplots(figsize=(9.2, 3.15))
    y = np.arange(len(rows))[::-1]
    for p, yi in zip(rows, y):
        a, b = p['a_score'], p['b_score']
        ax.plot([b,a],[yi,yi],color='#a9afb8',lw=1.6,zorder=1)
        ax.scatter(b,yi,s=58,facecolors='white',edgecolors=COLORS[p['b'].split()[0]],linewidths=1.6,zorder=3)
        ax.scatter(a,yi,s=58,color=COLORS[p['a'].split()[0]],marker='D',zorder=3)
        ax.annotate(f'{b:.3f}',(b,yi),xytext=(0,-12),textcoords='offset points',ha='center',va='top',fontsize=9)
        ax.annotate(f'{a:.3f}',(a,yi),xytext=(0,10),textcoords='offset points',ha='center',va='bottom',fontsize=9)
        ax.text(1.012,yi,f'+{a-b:.3f}',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=10,clip_on=False)
    ax.set_yticks(y,[f"{p['a']} vs. {p['b']}\n(n = {p['n']})" for p in rows])
    ax.set_xlim(.88, .99); ax.set_ylim(-.55,2.55)
    ax.xaxis.set_major_locator(MultipleLocator(.02)); ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xlabel('Mean Faithfulness (expanded axis)')
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0,pad=8); grid(ax,'x')
    ax.text(1.012,1.025,'A − B',transform=ax.transAxes,ha='left',va='bottom',fontsize=9)
    handles=[Line2D([0],[0],marker='D',color='none',markerfacecolor='#555555',markeredgecolor='#555555',label='A: first model',markersize=6),
             Line2D([0],[0],marker='o',color='none',markerfacecolor='white',markeredgecolor='#555555',label='B: second model',markersize=6)]
    fig.legend(handles=handles,loc='upper center',ncol=2,bbox_to_anchor=(.60,.99))
    fig.subplots_adjust(left=.31,right=.89,top=.81,bottom=.22)
    save(fig,out,'fig01a_common_valid.png')


def time_performance(data,out):
    rows = data['training']
    fig,ax=plt.subplots(figsize=(7.9,3.75))
    offsets={('Kanana',8):(8,6),('Kanana',16):(-5,-15),('Kanana',32):(8,7),('Qwen',8):(-12,10),('Qwen',16):(-12,-14),('Qwen',32):(8,-3)}
    for p in rows:
        m,r = p['model'],p['rank']
        ax.scatter(p['total_min'],p['faithfulness'],s=65,color=COLORS[m],marker=MARKERS[r],zorder=3)
        dx,dy=offsets[(m,r)]
        ax.annotate(f'r{r}',(p['total_min'],p['faithfulness']),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>0 else 'right',va='center',fontsize=10)
    ax.set(xlim=(12,34),ylim=(.87,.98),xlabel='Total training time (min)',ylabel='Validation Faithfulness')
    ax.xaxis.set_major_locator(MultipleLocator(4)); ax.yaxis.set_major_locator(MultipleLocator(.02)); ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    grid(ax,'both'); model_legend(fig,bbox_to_anchor=(.55,.985)); fig.subplots_adjust(left=.14,right=.97,bottom=.19,top=.84)
    save(fig,out,'fig02_time_faithfulness.png')


def efficiency(data,out):
    rows=data['training']; x=np.arange(3)
    fig,axs=plt.subplots(1,2,figsize=(9.5,3.5))
    for ax,metric,title,ylab,top,fmt in zip(axs,['epoch_min','gpu_gib'],['(a)  Epoch duration','(b)  Peak allocated GPU memory'],['Time (min/epoch)','Memory (GiB)'],[7.4,6.8],['.1f','.2f']):
        for i,m in enumerate(MODELS):
            rs=[next(r for r in rows if r['model']==m and r['rank']==k) for k in (8,16,32)]
            vals=[r[metric] for r in rs]
            bars=ax.bar(x+(i-.5)*.34,vals,width=.31,color=COLORS[m])
            ax.bar_label(bars,labels=[format(v,fmt) for v in vals],padding=3,fontsize=9.5)
        ax.set_title(title,loc='left',pad=7); ax.set(ylim=(0,top),ylabel=ylab,xticks=x,xticklabels=['8','16','32'],xlabel='LoRA rank');grid(ax)
    model_legend(fig,bbox_to_anchor=(.5,.99));fig.subplots_adjust(left=.085,right=.985,top=.82,bottom=.20,wspace=.33)
    save(fig,out,'fig02a_training_efficiency.png')


def checkpoints(data,out):
    rows=data['training'];fig,axs=plt.subplots(1,2,figsize=(9.5,3.45))
    for ax,m,letter in zip(axs,MODELS,'ab'):
        rs=[p for p in rows if p['model']==m]
        for p in rs:
            r=p['rank']; x=p['best_epoch']; y=p['min_val_loss']
            ax.scatter(x,y,s=64,marker=MARKERS[r],color=COLORS[m],zorder=3)
            ax.annotate(f'r{r}: {y:.3f}',(x,y),xytext=(9,6 if r!=8 else -10),textcoords='offset points',va='center',fontsize=9)
        lo=min(p['min_val_loss'] for p in rs); hi=max(p['min_val_loss'] for p in rs)
        ax.set_title(f'({letter})  {m}',loc='left',pad=8)
        ax.set(xlim=(.65,3.65),ylim=(lo-.012,hi+.012),xticks=[1,2,3],xlabel='Best epoch',ylabel='Minimum validation loss (nat/token)')
        ax.yaxis.set_major_locator(MultipleLocator(.01));ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'));grid(ax,'both')
    fig.subplots_adjust(left=.115,right=.975,top=.88,bottom=.21,wspace=.44)
    save(fig,out,'fig03_best_checkpoints.png')


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=root/'results/report/results.json')
    parser.add_argument('--out',type=Path,default=root/'results/report/figures')
    parser.add_argument('--baseline-csv', type=Path, default=root/'results/baseline-server-seed42/validation/by_category.csv')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.data.read_text(encoding='utf-8'))
    data['baseline_by_category']=read_baseline_csv(args.baseline_csv)
    baseline(data,args.out); paired(data,args.out); time_performance(data,args.out); efficiency(data,args.out); checkpoints(data,args.out)

if __name__=='__main__':main()
