# -*- coding: utf-8 -*-
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = Path(os.environ.get("LEAKAGE_OUT", ROOT / "results"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, json
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = str(OUT_DIR)
BLUE,ORANGE="#2a78d6","#eb6834"; INK,INK2="#0b0b0b","#52514e"; SURF="#ffffff"
LB,LO,LG="#e4eefb","#fdeae1","#f4f6f8"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
                     "savefig.facecolor":SURF,"figure.facecolor":SURF})
_res = OUT_DIR / "results.json"
_ref = ROOT / "results_reference.json"
R = json.load(open(_res if _res.exists() else _ref))
keys=list(R)
SH=["S1\ntoza","S2\nsirkulyar","S3\nqayta ishlash\noqishi","S4\ntakroriy\nyozuv","S5\nkonsept\nsiljishi"]

# -- Figure 1: which test fires in which scenario --
TESTS=["T1 daraxt (d=4)","T2 stump (d=1)","T3 permutatsiya","T4 qayta ishlash o‘rni",
       "T5 takroriy yozuv","T6 vaqt bo‘yicha bo‘linish"]
def cell(r,k):
    v=R[k]
    if r==0: return v["T1_daraxt_d4"], v["T1_daraxt_d4"]>0.95
    if r==1: return v["T2_stump_d1"],  v["T2_stump_d1"]>0.90
    if r==2: return v["T3_permutatsiya"], abs(v["T3_permutatsiya"]-0.5)>0.05
    if r==3: return (v.get("T4_farq"), v.get("T4_farq",0)>0.05) if "T4_farq" in v else (None,False)
    if r==4: return v["T5_takror_%"], v["T5_takror_%"]>1.0
    if r==5: return (v.get("T6_farq"), v.get("T6_farq",0)>0.05) if "T6_farq" in v else (None,False)

fig,ax=plt.subplots(figsize=(8.6,4.0))
for r in range(6):
    for c,k in enumerate(keys):
        val,fire=cell(r,k)
        fc = LO if fire else (LG if val is not None else "#ffffff")
        ec = ORANGE if fire else "#d9d9d6"
        ax.add_patch(FancyBboxPatch((c,5-r),0.94,0.9,boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=fc,ec=ec,lw=1.5 if fire else 0.9))
        if val is None: txt="—"
        elif r==4: txt=f"{val:.1f}%"
        elif r in (3,5): txt=f"+{val:.3f}"
        else: txt=f"{val:.3f}"
        ax.text(c+0.47,5-r+0.45,txt,ha="center",va="center",fontsize=8.6,
                color=ORANGE if fire else INK, fontweight="bold" if fire else "normal")
ax.set_xlim(-0.05,5.05); ax.set_ylim(-0.75,6.1)
ax.set_xticks([c+0.47 for c in range(5)]); ax.set_xticklabels(SH,fontsize=8)
ax.set_yticks([5-r+0.45 for r in range(6)]); ax.set_yticklabels(TESTS,fontsize=8.4)
ax.xaxis.set_ticks_position("top"); ax.xaxis.set_label_position("top")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.text(2.5,-0.5,"To‘q rangdagi katak — test ishga tushdi (xato aniqlandi). "
                 "S1 nazorat ustunida hech bir test ishlamasligi kerak.",
        ha="center",fontsize=7.6,color=INK2)
plt.tight_layout(); plt.savefig(f"{OUT}/md_1rasm.png",dpi=400,bbox_inches="tight",facecolor=SURF)
plt.close(); print("1-rasm OK")

# -- Figure 2: the magnitude of three errors --
fig,axes=plt.subplots(1,3,figsize=(11.8,3.5))
def clean(a):
    a.grid(True,axis="y",color="#d9d9d6",lw=.8,zorder=0); a.set_axisbelow(True)
    for s in ("top","right"): a.spines[s].set_visible(False)

ax=axes[0]; v=R[keys[1]]
b=ax.bar(["asosiy\nmodel","bitta bo‘linishli\ndaraxt (d=1)"],[v["AUC_asosiy"],v["T2_stump_d1"]],
         color=[BLUE,ORANGE],width=.55,zorder=3)
for rr,val in zip(b,[v["AUC_asosiy"],v["T2_stump_d1"]]):
    ax.text(rr.get_x()+rr.get_width()/2,val+0.012,f"{val:.3f}",ha="center",fontsize=8.6)
ax.axhline(0.5,ls=":",lw=1,color=INK2); ax.set_ylim(0,1.12); ax.set_ylabel("AUC")
clean(ax); ax.set_title("a) Sirkulyarlik: bitta bo‘linish\nbutun modelni takrorlaydi",fontsize=9,loc="left")

ax=axes[1]; v=R[keys[2]]
b=ax.bar(["CV dan\ntashqarida","CV\nichida"],[v["T4_tashqarida"],v["T4_ichida"]],
         color=[ORANGE,BLUE],width=.55,zorder=3)
for rr,val in zip(b,[v["T4_tashqarida"],v["T4_ichida"]]):
    ax.text(rr.get_x()+rr.get_width()/2,val+0.012,f"{val:.3f}",ha="center",fontsize=8.6)
ax.axhline(0.5,ls=":",lw=1,color=INK2); ax.set_ylim(0,1.0); ax.set_ylabel("AUC")
ax.annotate(f"soxta o‘sish\n+{v['T4_farq']:.3f}",(0.5,0.90),ha="center",fontsize=8,color=ORANGE)
clean(ax); ax.set_title("b) Belgi tanlashning o‘rni\n(300 ta shovqinli belgi)",fontsize=9,loc="left")

ax=axes[2]; v=R[keys[4]]
b=ax.bar(["tasodifiy\nbo‘linish","vaqt bo‘yicha\nbo‘linish"],[v["T6_tasodifiy"],v["T6_vaqt"]],
         color=[ORANGE,BLUE],width=.55,zorder=3)
for rr,val in zip(b,[v["T6_tasodifiy"],v["T6_vaqt"]]):
    ax.text(rr.get_x()+rr.get_width()/2,val+0.012,f"{val:.3f}",ha="center",fontsize=8.6)
ax.axhline(0.5,ls=":",lw=1.2,color=INK2)
ax.text(1.42,0.515,"tasodif darajasi",fontsize=7.4,color=INK2,ha="right")
ax.set_ylim(0,0.82); ax.set_ylabel("AUC")
clean(ax); ax.set_title("c) Konsept siljishi: tasodifiy bo‘linish\nyemirilishni yashiradi",fontsize=9,loc="left")
plt.tight_layout(); plt.savefig(f"{OUT}/md_2rasm.png",dpi=400,bbox_inches="tight",facecolor=SURF)
print("2-rasm OK")
