"""Publication diagrams of the principal reduced-capacity UM-C5 models.

Run from the project root: python src/viz/c5_architecture_figures.py
Drawn from src/architectures/{models,features,config}.py, not model scores.
Each figure is a per-station view; network-wide parameters are shared within a
task, and the three tasks are trained separately. PNG and vector PDF outputs.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch, FancyArrowPatch
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "figures" / "c5" / "architectures"
OUT.mkdir(parents=True, exist_ok=True)

# Restrained scientific-paper palette, matching the visual language of the reference.
C = {
    "neutral": ("#f3f3f3", "#74777a"),
    "blue": ("#e1eaf7", "#6c92c5"),
    "green": ("#e3efdc", "#80a26e"),
    "orange": ("#fbead5", "#cb9a53"),
    "purple": ("#ebdff1", "#9d78b3"),
    "pink": ("#f7e1e1", "#c88588"),
    "teal": ("#dcefee", "#6a9c9a"),
}
INK = "#262a30"
MUTED = "#555c65"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "pdf.fonttype": 42, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "mathtext.fontset": "dejavusans"})


def canvas(title, subtitle, height=7.6):
    fig, ax = plt.subplots(figsize=(18.6, height * .89))
    fig.subplots_adjust(left=.026, right=.984, bottom=.03, top=.985)
    ax.set(xlim=(0, 21), ylim=(0, height))
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.text(.2, height - .25, title, fontsize=18, fontweight="bold", color=INK, va="top")
    ax.text(.2, height - .68, subtitle, fontsize=10.6, color=MUTED, va="top")
    return fig, ax


def label(ax, x, y, s, fs=10, color=INK, ha="center", **kw):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, **kw)


def block(ax, x, y, w, h, s, kind="neutral", fs=11, sub=None):
    fc, ec = C[kind]
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.15, zorder=2))
    label(ax, x + w/2, y + h/2 + (.13 if sub else 0), s, fs=fs, zorder=3)
    if sub:
        label(ax, x+w/2, y+.19, sub, fs=8.9, color=MUTED, zorder=3)
    return x + w, y + h/2


def line(ax, points, arrow=True, color=INK, lw=1.25, ls="-"):
    # Orthogonal routing; arrow only on the final segment.
    if len(points)>2:
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=1)
    a, b = points[-2:]
    if arrow:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                    color=color, linewidth=lw, linestyle=ls,
                                    shrinkA=0, shrinkB=0, zorder=4))
    else:
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,ls=ls,zorder=1)


def node(ax, x, y, symbol="+", radius=.15):
    ax.add_patch(Circle((x,y),radius,facecolor="white",edgecolor=INK,lw=1.15,zorder=5))
    label(ax,x,y,symbol,fs=10,zorder=6)


def group(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.08,rounding_size=.13",
                                fill=False, edgecolor="#a6a9ad", lw=1.0,
                                linestyle=(0,(4,3)), zorder=0))
    label(ax,x+.17,y+h-.23,title,fs=11.5,ha="left",fontweight="bold")


def matrix(ax, x, y, w, h, rows=9, cols=7, title=None, dim=None):
    """Stylised tensor grid, not one tile per actual channel/sample."""
    # A shallow second slice gives the tensor-block appearance.
    ax.add_patch(Polygon([(x,y+h),(x+.15,y+h+.14),(x+w+.15,y+h+.14),(x+w,y+h)],
                         closed=True, facecolor="#e8eef4", edgecolor="#afb7c2",lw=.7))
    ax.add_patch(Polygon([(x+w,y),(x+w+.15,y+.14),(x+w+.15,y+h+.14),(x+w,y+h)],
                         closed=True,facecolor="#d4e0ed",edgecolor="#afb7c2",lw=.7))
    for i in range(rows):
        for j in range(cols):
            kind = ["blue","green","orange","purple"][((i//3)+(j//2))%4]
            fc=C[kind][0] if (i+j)%5!=0 else "#f7f7f7"
            ax.add_patch(Rectangle((x+j*w/cols,y+i*h/rows),w/cols,h/rows,
                                  facecolor=fc,edgecolor="#aeb7c4",lw=.35))
    if title: label(ax,x+w/2,y+h+.35,title,fs=10.3,fontweight="normal")
    if dim: label(ax,x+w/2,y-.24,dim,fs=10.5)


def foot(ax, text):
    label(ax,.18,.16,text,fs=9,ha="left",color=MUTED)


def task_output(ax,x,y,w=2.42,h=1.55):
    fc,ec=C["neutral"]
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=1.1,zorder=2))
    label(ax,x+w/2,y+h-.27,"Forecast per horizon",fs=11.3,fontweight="bold",zorder=3)
    label(ax,x+w/2,y+h-.67,"Flow: softplus + $\\epsilon$",fs=9.0,zorder=3)
    label(ax,x+w/2,y+.45,"Status: softmax",fs=9.5,zorder=3)
    label(ax,x+w/2,y+.17,"empty / normal / full",fs=8.4,color=MUTED,zorder=3)


def residual_detail(ax, x, y, w=7.0):
    # One residual block; repeated twice in HorizonHead.
    group(ax,x,y,w,1.55,"Inside each residual MLP")
    cy=y+.52
    x0=x+.23
    widths=[1.1,1.03,.89,1.03]
    names=["LayerNorm","Linear","GELU","Linear"]
    colors=["green","blue","orange","blue"]
    start=x0+.20
    line(ax,[(x0,cy),(start,cy)])
    sx=start
    for i,(ww,tx,k) in enumerate(zip(widths,names,colors)):
        block(ax,sx,cy-.23,ww,.46,tx,k,fs=8.3)
        if i<3: line(ax,[(sx+ww,cy),(sx+ww+.27,cy)])
        sx+=ww+.27
    j=x+w-.68
    line(ax,[(sx-.27,cy),(j-.14,cy)])
    node(ax,j,cy)
    line(ax,[(x0,cy),(x0,cy+.36),(j,cy+.36),(j,cy+.14)])
    line(ax,[(j+.14,cy),(x+w-.13,cy)])


def horizon(ax, x, y, width, enc_width, outx):
    """Common horizon head, kept compact enough for both encoder diagrams."""
    cy=y
    group(ax,x,cy-1.02,width,3.45,"Direct horizon-conditioned head")
    j=x+.34
    node(ax,j,cy,"C")
    # Side input at the same head, used for each of the 4 horizons.
    bx=x+.83
    block(ax,bx,cy+1.11,3.90,.77,"Seasonal anchors + profile + context", "purple",fs=9.0,
          sub="hb: 56 flow / 57 status + one-hot (4)")
    line(ax,[(bx,cy+1.50),(j,cy+1.50),(j,cy+.16)])
    a=x+.78
    b=x+2.55
    c=x+4.86
    block(ax,a,cy-.59,1.42,1.18,"Linear\nGELU","orange",fs=10.5,sub=str(enc_width)+" hidden")
    line(ax,[(j+.15,cy),(a,cy)])
    block(ax,b,cy-.59,1.94,1.18,"Residual MLP\n× 2","purple",fs=10.5)
    line(ax,[(a+1.42,cy),(b,cy)])
    block(ax,c,cy-.59,1.22,1.18,"Linear","blue",fs=10.5,sub="K = 1 / 3")
    line(ax,[(b+1.94,cy),(c,cy)])
    line(ax,[(c+1.22,cy),(outx,cy)])
    task_output(ax,outx,cy-.775,2.45,1.55)
    label(ax,outx+1.225,cy-1.00,"4 horizons: 15, 30, 60, 180 min",fs=8.9,color=MUTED)


def figure_a1():
    fig,ax=canvas("A1  |  SeasonGRU", "Seasonal multi-resolution recurrent architecture · reduced C5 configuration",7.5)
    cy=3.70
    matrix(ax,.43,cy-.72,1.82,1.44,title="Recent history",dim=r"$96\times32$")
    block(ax,2.96,cy-.73,1.88,1.46,"GRU","blue",fs=14,sub="hidden size 32")
    line(ax,[(2.43,cy),(2.96,cy)])
    label(ax,5.12,cy+.27,"Last state",fs=9.2,ha="left")
    line(ax,[(4.84,cy),(6.26,cy)])
    node(ax,6.42,cy,"C")
    block(ax,4.93,5.24,3.00,.80,"Recent statistics R", "green",fs=10.4,
          sub="28 features · 1 / 3 / 6 / 24 h")
    block(ax,4.93,1.89,3.00,.83,"Station identity + context", "teal",fs=10.2,
          sub="8-d embedding + 44 static/calendar")
    line(ax,[(6.42,5.24),(6.42,cy+.15)])
    line(ax,[(6.42,2.72),(6.42,cy-.15)])
    block(ax,6.94,cy-.62,1.92,1.24,"Fusion Linear\n+ GELU","orange",fs=11.2,sub="112 → 48")
    line(ax,[(6.57,cy),(6.94,cy)])
    label(ax,9.25,cy+.26,"48",fs=9.2)
    horizon(ax,9.72,cy,6.55,48,17.84)
    line(ax,[(8.86,cy),(10.06-.15,cy)])
    residual_detail(ax,9.74,.52,6.54)
    foot(ax,"Per-station view; weights shared across 1,200 stations within one task.  C = concatenate.  Three independently trained tasks; no graph propagation.")
    return fig


def mixer_row(ax,cy,n,d,pool_desc,kind):
    block(ax,3.05,cy-.47,1.79,.94,pool_desc,"neutral",fs=9.5,sub=f"{n} × 32")
    line(ax,[(4.84,cy),(5.21,cy)])
    block(ax,5.21,cy-.47,1.13,.94,"Linear","blue",fs=10,sub=f"{n} × {d}")
    line(ax,[(6.34,cy),(6.71,cy)])
    block(ax,6.71,cy-.47,1.55,.94,"MixBlock\n× 2",kind,fs=10.2)
    line(ax,[(8.26,cy),(8.63,cy)])
    block(ax,8.63,cy-.47,1.18,.94,"Mean\nPool","green",fs=9.4,sub="16")


def figure_a2():
    fig,ax=canvas("A2  |  MS-ID Mixer","Multi-scale identity mixer · reduced C5 configuration",8.65)
    cy=4.63
    matrix(ax,.34,cy-.68,1.62,1.36,title="Recent history",dim=r"$96\times32$")
    join=2.40
    line(ax,[(2.13,cy),(join,cy)],False)
    for y,n,p,k in [(6.30,16,"Last 16 bins\n15-min tokens","blue"),
                   (4.63,24,"Masked pool ×4\n1-h tokens","teal"),
                   (2.96,8,"Masked pool ×12\n3-h tokens","purple")]:
        line(ax,[(join,cy),(join,y),(3.05,y)] if y!=cy else [(join,cy),(3.05,cy)])
        mixer_row(ax,y,n,16,p,k)
    j=10.50
    node(ax,j,cy,"C")
    for y in (6.30,4.63,2.96):
        line(ax,[(9.81,y),(10.14,y),(10.14,cy),(j-.15,cy)] if y!=cy else [(9.81,y),(j-.15,cy)])
    block(ax,10.92,cy-.65,1.66,1.30,"Fusion\nLinear + GELU","orange",fs=10.2,sub="128 → 32")
    line(ax,[(j+.15,cy),(10.92,cy)])
    block(ax,10.65,7.15,2.89,.57,"R (28) + ID (8) + context (44)","teal",fs=9.1)
    # Route the shared side inputs along the gap before fusion, not across the stage labels.
    line(ax,[(10.65,7.43),(j,7.43),(j,cy+.15)])
    # Compact common head, with per-horizon inputs and exact residual depth.
    group(ax,13.05,cy-1.0,5.02,3.33,"Direct horizon-conditioned head")
    node(ax,13.41,cy,"C")
    line(ax,[(12.58,cy),(13.26,cy)])
    block(ax,13.75,cy+1.0,3.90,.77,"Seasonal anchors + profile + context","purple",fs=9.2,
          sub="hb: 56 / 57  +  horizon one-hot (4)")
    line(ax,[(13.75,cy+1.39),(13.41,cy+1.39),(13.41,cy+.15)])
    block(ax,13.8,cy-.6,1.15,1.2,"Linear\nGELU","orange",fs=9.4,sub="32")
    line(ax,[(13.56,cy),(13.8,cy)])
    block(ax,15.28,cy-.6,1.36,1.2,"Residual\nMLP × 2","purple",fs=9.8)
    line(ax,[(14.95,cy),(15.28,cy)])
    block(ax,16.99,cy-.6,.85,1.2,"Linear","blue",fs=9.3,sub="1 / 3")
    line(ax,[(16.64,cy),(16.99,cy)])
    task_output(ax,18.46,cy-.775,2.43,1.55)
    line(ax,[(17.84,cy),(18.46,cy)])
    label(ax,19.67,cy-1.05,"15 / 30 / 60 / 180 min",fs=9.0,color=MUTED)
    # Expanded actual MixBlock: two residual branches, normalization followed
    # by token-wise and feature-wise linear MLPs with GELU between the linears.
    group(ax,3.05,.54,14.98,1.54,"Inside one MixBlock (independent weights at each scale)")
    y=1.05
    stages=[(3.58,1.32,"LN","green"),(5.23,2.46,"Token MLP","blue"),
            (8.62,1.20,"LN","green"),(10.15,2.45,"Feature MLP","purple")]
    for xx,ww,t,k in stages:
        sub=None
        if t=="Token MLP": sub="T → 32 → T, GELU"
        if t=="Feature MLP": sub="16 → 32 → 16, GELU"
        block(ax,xx,y-.25,ww,.50,t,k,fs=9.3,sub=sub)
    line(ax,[(3.22,y),(3.58,y)])
    line(ax,[(4.90,y),(5.23,y)])
    node(ax,8.15,y)
    line(ax,[(7.69,y),(8.0,y)])
    line(ax,[(3.22,y),(3.22,y+.38),(8.15,y+.38),(8.15,y+.15)])
    line(ax,[(8.30,y),(8.62,y)])
    line(ax,[(9.82,y),(10.15,y)])
    node(ax,13.08,y)
    line(ax,[(12.60,y),(12.93,y)])
    line(ax,[(8.40,y),(8.40,y+.38),(13.08,y+.38),(13.08,y+.15)])
    line(ax,[(13.23,y),(13.72,y)])
    label(ax,15.75,y,"Output: same T × 16\nT = 16, 24 or 8",fs=9.6)
    foot(ax,"Masked pooling averages flow over observed bins; availability becomes coverage.  C = concatenate.  Other channels use ordinary means.  Independent tasks; no graph propagation.")
    return fig


def figure_a3():
    fig,ax=canvas("A3  |  RASP-Net","Reliability-aware seasonal profile residual network · principal local core, reduced C5 configuration",8.75)
    group(ax,.30,2.47,16.60,4.97,"Flow forecast — arrivals OR departures (separate models)")
    # Anchor lane
    block(ax,.65,5.93,2.55,.72,"Causal seasonal profile","purple",fs=10.1,sub="p₀ = expected count")
    block(ax,3.78,5.93,2.01,.72,"Inverse softplus","purple",fs=10.2)
    line(ax,[(3.2,6.29),(3.78,6.29)])
    # Seasonal correction
    block(ax,.65,4.51,3.10,1.00,"R + hb + ID + ctx + h","teal",fs=10.4,sub="28 + 56 + 8 + 44 + 4")
    block(ax,4.35,4.51,2.88,1.00,"Linear + GELU\nResidual MLP","orange",fs=10.5,sub="48 hidden")
    line(ax,[(3.75,5.01),(4.35,5.01)])
    block(ax,7.77,4.51,1.63,1.00,"Linear","blue",fs=11,sub="1")
    line(ax,[(7.23,5.01),(7.77,5.01)])
    label(ax,10.19,5.24,r"$\Delta_{\mathrm{season}}$",fs=12)
    # Local deviation encoder
    matrix(ax,.70,2.94,1.16,.91,rows=8,cols=3,title=None,dim=r"$16\times3$")
    label(ax,1.27,4.07,"Local anomaly",fs=9.4)
    block(ax,2.43,2.94,2.15,.91,"Flatten + R + state\n+ ID + ctx","teal",fs=9.2,sub="157 features")
    line(ax,[(2.01,3.395),(2.43,3.395)])
    block(ax,5.00,2.94,2.13,.91,"2 × Linear + GELU","orange",fs=9.4,sub="48 hidden")
    line(ax,[(4.58,3.395),(5,3.395)])
    block(ax,7.60,2.94,2.00,.91,"Append h → Linear\nGELU → Linear","blue",fs=9.4,sub="52 → 48 → 1")
    line(ax,[(7.13,3.395),(7.60,3.395)])
    mult=10.99
    node(ax,mult,3.395,"×",.17)
    line(ax,[(9.60,3.395),(mult-.17,3.395)])
    label(ax,10.25,3.70,r"$\Delta_{\mathrm{local}}$",fs=11.5)
    block(ax,10.13,2.62,1.72,.44,"Coverage q", "green",fs=9.2)
    line(ax,[(10.99,3.06),(10.99,3.225)])
    # Addition junction: seasonal in middle, base above, gated local below.
    sx=12.60; sy=5.01
    node(ax,sx,sy,"+",.20)
    line(ax,[(5.79,6.29),(sx,6.29),(sx,sy+.20)])
    label(ax,9.54,6.51,r"$\mathrm{softplus}^{-1}(p_0)$",fs=11.5)
    line(ax,[(9.40,5.01),(sx-.20,sy)])
    line(ax,[(mult+.17,3.395),(sx,3.395),(sx,sy-.20)])
    block(ax,13.27,4.43,2.02,1.16,"Softplus + $\\epsilon$","green",fs=10.2,sub="positive mean count")
    line(ax,[(sx+.20,sy),(13.27,sy)])
    block(ax,17.45,4.30,3.12,1.42,"Flow forecast","neutral",fs=13,sub="15 / 30 / 60 / 180 min")
    line(ax,[(15.29,sy),(17.45,sy)])
    label(ax,14.28,3.77,"No graph branch in C5 core",fs=9.3,color=MUTED)
    # Status branch: parallel representation of the separate status implementation.
    group(ax,.30,.47,20.29,1.58,"Status forecast — independently trained RASPStatus (same correction design; three logits)")
    cy=1.01
    block(ax,.65,cy-.26,3.20,.52,"Log profile frequencies", "purple",fs=10)
    node(ax,4.21,cy)
    block(ax,4.61,cy-.26,3.13,.52,"Seasonal correction (3)", "orange",fs=10)
    # use explicit plus signs along a flat equation, not a sequential feature transform
    # circles are placed *between* terms to denote elementwise addition.
    node(ax,8.10,cy)
    block(ax,8.50,cy-.26,3.03,.52,"Local correction (3)", "blue",fs=10)
    label(ax,11.87,cy,"=",fs=13)
    block(ax,12.24,cy-.26,2.02,.52,"3 logits", "neutral",fs=10.2)
    line(ax,[(14.26,cy),(14.69,cy)])
    block(ax,14.69,cy-.26,1.62,.52,"Softmax","green",fs=10)
    line(ax,[(16.31,cy),(16.74,cy)])
    block(ax,16.74,cy-.26,3.53,.52,"Empty / normal / full", "neutral",fs=10.1)
    label(ax,18.98,2.79,"q = observed flow fraction\nin last 16 bins (4 hours)",fs=10,color=MUTED)
    foot(ax,"R = recent statistics; hb = horizon-specific anchors/profile; ctx = static and calendar context; h = horizon one-hot.  No q attenuation in status branch.")
    return fig


def main():
    panels=[("A1_SeasonGRU",figure_a1()),("A2_MS_ID_Mixer",figure_a2()),("A3_RASP_Net",figure_a3())]
    with PdfPages(OUT/"C5_architecture_diagrams.pdf") as pdf:
        for name,fig in panels:
            fig.savefig(OUT/(name+".png"),dpi=220)
            fig.savefig(OUT/(name+".pdf"))
            pdf.savefig(fig)
            plt.close(fig)
    print(OUT)


if __name__=="__main__":
    main()
