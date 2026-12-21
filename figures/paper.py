"""Draw the paper's four vector figures from model outputs and exact expressions."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT.parent/"reproduction"
NAVY = "#24354A"
N, F, A = "#A53B16", "#6040A0", "#007368"
plt.rcParams.update({
    "font.size":9, "pdf.fonttype":42, "ps.fonttype":42, "font.family":"DejaVu Sans",
    "axes.labelcolor":NAVY, "axes.edgecolor":NAVY, "axes.spines.right":False,
    "axes.spines.top":False, "axes.linewidth":.75, "axes.axisbelow":True,
    "xtick.color":NAVY, "ytick.color":NAVY, "text.color":NAVY,
    "legend.frameon":False, "legend.fontsize":8.4, "lines.linewidth":1.6,
    "mathtext.fontset":"dejavusans", "axes.labelpad":3,
})


def read(rel):
    return json.loads((DATA/rel).read_text(encoding="utf-8"))


def label(ax, name):
    ax.text(0,1.055,name,va="bottom",ha="left",weight="bold",fontsize=9.6,
            transform=ax.transAxes)
    ax.grid(axis="y",color="#dce2e7",lw=.6)


def save(fig, name):
    fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def branches():
    data = read("audit/observables.json")["chen"]["orbits"]
    row = read("audit/coefficients.json")["chen"]
    fig, axs = plt.subplots(1,3,figsize=(7.35,2.95))
    fig.subplots_adjust(left=.067,right=.985,top=.75,bottom=.195,wspace=.50)
    columns = ["rate_pp","period_seconds","radial"]
    headings = ["a   Rate excursion", "b   Period (ms)", "c   Radial multiplier"]
    anchor = [0,1000*float(row["period_seconds"]),1]
    styles = [("N","Native",N,"--","o"),("F","Reciprocal",F,"-.","^"),("A","Availability",A,"-","s")]
    for j,(ax,col,title,h0) in enumerate(zip(axs,columns,headings,anchor)):
        label(ax,title)
        ax.axvline(0,color="#87929e",ls=":",lw=.9)
        if j==2:
            ax.axhline(1,color=NAVY,lw=.9)
        for arm,name,color,ls,marker in styles:
            points = [v["laws"][arm] for v in data]
            x = [1e4*p["offset"] for p in points]
            y = [p["fine"][col]*(1000 if j==1 else 1) for p in points]
            ax.plot([0]+x,[h0]+y,ls,color=color,lw=1.35)
            ax.scatter(x,y,s=19 if arm!="F" else 26,marker=marker,color=color,
                       edgecolor="white",lw=.5,zorder=3)
        ax.scatter(0,h0,marker="o",s=21,facecolor="white",edgecolor=NAVY,lw=1,zorder=4)
        ax.set_xlim(-6.55,6.55)
        ax.set_xticks([-6,-3,0,3,6])
        ax.set_xlabel(r"$10^4\,(I-I_H)$")
        ax.tick_params(labelsize=8)
    axs[0].set_ylim(-.009,.22)
    axs[0].set_yticks([0,.05,.1,.15,.2])
    axs[1].set_yticks([467,469,471,473,475])
    axs[1].set_ylim(466.6,475.4)
    axs[2].set_ylim(.991,1.011)
    axs[2].set_yticks([.992,.996,1,1.004,1.008])
    axs[2].text(.035,.82,"Unstable",transform=axs[2].transAxes,fontsize=8)
    axs[2].text(.95,.16,"Stable",transform=axs[2].transAxes,ha="right",fontsize=8)
    handles = [Line2D([],[],color=color,ls=ls,marker=marker,ms=4.5,label=f"{name} ({arm})")
               for arm,name,color,ls,marker in styles]
    handles.append(Line2D([],[],color=NAVY,mfc="white",marker="o",ls="none",ms=5,label="Hopf limit"))
    fig.legend(handles=handles,ncol=4,loc="upper center",bbox_to_anchor=(.5,1.01),columnspacing=1.8)
    save(fig,"Figure_1")


def variation():
    """Panel a uses the five recalibrations. Panel b uses the exact logistic polynomials."""
    settings = read("open_loop/chen_miller_hopf/availability_and_sensitivity.json")
    rows = settings["bounded_secondary_sensitivity"]
    limits = read("curved_clock/scalar_logistic_family_results.json")["sign_boundaries"]
    intervals = np.array([limits["decimal_boundaries_native_and_reciprocal"][1::2],
                          limits["availability_fixed_roots_numeric"]]).T
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.28,3.10))
    fig.subplots_adjust(left=.083,right=.981,top=.745,bottom=.185,wspace=.295)
    label(ax,"a   Chen–Miller circuit")
    label(bx,"b   One rate and one resource")
    for panel in [ax,bx]:
        panel.axhline(0,color=NAVY,lw=.85)
        panel.tick_params(labelsize=8)
        panel.set_ylabel(r"$\ell_1$",rotation=0,labelpad=9)
    handles = []
    x = [r["w"] for r in rows]
    for key,name,col,ls,m in [("native","Native (N)",N,"--","o"),
                              ("reciprocal","Reciprocal (F)",F,"-.","^"),
                              ("availability","Availability (A)",A,"-","s")]:
        line, = ax.plot(x,[r["l1"][key]["l1"] for r in rows],label=name,color=col,ls=ls,
                        marker=m,ms=5,mec="white",mew=.45)
        handles.append(line)
    x0 = settings["reciprocal_zero_w38_to_40"]
    ax.scatter(x0,0,s=21,fc="white",ec=F,lw=1,zorder=4)
    ax.annotate(f"{x0:.2f}",(x0,0),xytext=(x0+.2,-.92),color=F,fontsize=8.5,
                arrowprops=dict(arrowstyle="-",color=F,lw=.7,shrinkB=4))
    ax.set_xticks(x)
    ax.set(xlim=(35.6,44.4),ylim=(-2.62,2.25),xlabel=r"Recurrent weight $w$")
    p = np.unique(np.r_[np.linspace(.13,.53,1201),1/6,.5])
    denom = 9*(1-p)**2*(1+20*p*p)
    f = 20*(172*p*p-109*p+12)/denom
    a = 25*(152*p*p-107*p+15)/denom
    for lo,hi in intervals:
        bx.axvspan(lo,hi,color="#e1e9f4",zorder=-3)
    mask = (p==1/6) | (p==.5)
    for series,col,ls,m in [(f,F,"-.","^"),(a,A,"-","s")]:
        bx.plot(p,series,ls,color=col)
        bx.scatter(p[mask],series[mask],color=col,s=29,marker=m,edgecolor="white",lw=.45,zorder=3)
    if not (np.allclose(f[mask],[-20/7,20/27]) and np.allclose(a[mask],[25/7,-25/27])):
        raise ArithmeticError("logistic witnesses")
    bx.set_xticks([1/6,.25,.375,.5],[r"$1/6$",r"$1/4$",r"$3/8$",r"$1/2$"])
    bx.set_yticks([-8,-4,0,4,8])
    bx.set(xlim=(.13,.53),ylim=(-9.6,10.9),xlabel=r"Steady rate $r_0$ in the retuned family")
    from matplotlib.patches import Patch
    handles.append(Patch(fc="#e1e9f4",label="Opposite F and A signs in b"))
    fig.legend(handles=handles,ncol=4,loc="upper center",bbox_to_anchor=(.5,1.01),
               columnspacing=1.45,handletextpad=.6,fontsize=8.2)
    save(fig,"Figure_2")


def step():
    row = read("audit/coefficients.json")["chen"]
    k = float(row["k"])
    a = 1+(k-1)/2
    b0, b1 = 1/k, 1/a
    half = 250*np.log(2)/k
    time = np.sort(np.r_[np.linspace(0,360,721),half])
    w = np.exp(-k*time/250)
    b_n = b1+(b0-b1)*np.exp(-a*time/250)
    b_a = w*b0+(1-w)*b1
    b_f = 1/(w/b0+(1-w)/b1)
    gap = w*(1-w)*(b1-b0)**2/(w*b1+(1-w)*b0)
    if not np.allclose(b_a-b_f,gap,atol=2e-16,rtol=0):
        raise ArithmeticError("rate step identity")
    with (OUT/"step.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["ms","N","F","A","A_minus_F"])
        writer.writerows(zip(time,b_n,b_f,b_a,gap))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.12,2.67))
    fig.subplots_adjust(left=.085,right=.983,top=.827,bottom=.206,wspace=.32)
    label(ax,"a   Availability after the rate step")
    label(bx,"b   Difference between filters")
    i = np.argmin(abs(time-half))
    for cur,col,ls,name in ((b_n,N,"--","Native"),(b_f,F,"-.","Reciprocal"),(b_a,A,"-","Availability")):
        ax.plot(time,cur,color=col,ls=ls,label=name)
    ax.axhline(b1,color="#78838f",ls=":",lw=.85)
    ax.set_yticks([.21,.25,.30,.35])
    ax.set_ylim(.203,.364)
    ax.set_ylabel(r"$b$")
    ax.legend(loc="lower right",fontsize=8,borderpad=.15,labelspacing=.3,handlelength=2.5)
    bx.plot(time,gap,color=NAVY)
    bx.scatter(half,gap[i],s=25,facecolor="white",edgecolor=NAVY,zorder=4)
    bx.annotate(f"{gap[i]:.5f} at {half:.1f} ms",
                (half,gap[i]),xytext=(109,.0167),fontsize=8.5,va="center",
                arrowprops=dict(arrowstyle="-",color=NAVY,lw=.75,shrinkB=4))
    bx.set_ylabel(r"$b_A-b_F$")
    bx.set_ylim(-.00045,.019)
    bx.set_yticks([0,.005,.01,.015])
    for panel in [ax,bx]:
        panel.axvline(half,color="#78838f",lw=.95,ls=":",zorder=0)
        panel.set_xlim(0,360)
        panel.set_xlabel("Time after step (ms)")
        panel.set_xticks([0,60,120,180,240,300,360])
        panel.tick_params(labelsize=8)
    save(fig,"Figure_3")


def fold():
    nf = read("generalized_hopf/results.json")
    ode = read("generalized_hopf/full_ode_fold/full_ode_fold_results.json")
    beta = float(nf["physical_time_radial_beta_theta"])
    gamma = float(nf["radial_quintic_Re_g32"])
    c = -float(nf["fold_mu_minus_one_leading_quadratic_coefficient"])
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.2,2.65))
    fig.subplots_adjust(left=.09,right=.98,top=.82,bottom=.215,wspace=.34)
    label(ax,"a   Fold of periodic orbits")
    label(bx,r"b   Radii at $\theta-\theta_* = 0.04$")
    t = np.linspace(0,.05,401)
    ax.fill_between(t,-1e4*c*t*t,0,facecolor="#e2f1ef")
    ax.plot(t,-1e4*c*t*t,color=NAVY,label="Leading fold curve")
    ax.axhline(0,color=NAVY,lw=.9)
    points = ode["delta_theta_runs"]
    ax.scatter([z["delta_theta"] for z in points],
               [(z["fold_mu"]-1)*1e4 for z in points],
               color=N,marker="D",s=26,edgecolor="white",lw=.5,zorder=3,label="Shooting")
    ax.set(xlabel=r"$\theta-\theta_*$",ylabel=r"$10^4\,(\mu-1)$",xlim=(0,.05),ylim=(-1.5,.1))
    ax.legend(loc="lower left",fontsize=8)
    ax.text(.038,-.18,"Two cycles",ha="center",fontsize=8,color=A)
    s = np.linspace(0,1,501)
    mu = -c*.04**2*(1-s*s)
    r = np.sqrt(-beta*.04/(2*gamma))
    bx.plot(1e4*mu,r*np.sqrt(1+s),color=A,label="Stable")
    bx.plot(1e4*mu,r*np.sqrt(1-s),color=N,ls="--",label="Unstable")
    bx.set(xlabel=r"$10^4\,(\mu-1)$",ylabel="Normal form radius",xlim=(-.90,.02),ylim=(0,.265))
    bx.legend(loc="lower left",fontsize=8)
    save(fig,"Figure_S1")


if __name__ == "__main__":
    branches()
    variation()
    step()
    fold()
