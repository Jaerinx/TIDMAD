"""Paper Figure 5 using the sampled science-data limit."""
from numpy import *
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PlotFuncs_TIDMAD import FigSetup, AxionPhoton, MySaveFig, line_background

raw_ABRA_limit_file = "limit_data/TIDMAD_raw_limits_sampled.csv"
denoised_ABRA_limit_file = "limit_data/TIDMAD_denoised_FCNet_limits.csv"
fig_name = "results/figures/AxionPhoton_sampled"

fig, ax = FigSetup(Shape="Rectangular", ylab=r"$|g_{a\gamma\gamma}|$ [GeV$^{-1}$]", mathpazo=True)

col = [120/255, 120/255, 120/255]
AxionPhoton.SHAFT_TIDMAD(ax, col=col, edgealpha=1, alpha=1)
col = [240/255, 240/255, 240/255]
AxionPhoton.LowMassAstroBounds_TIDMAD(ax, col=col)
AxionPhoton.QCDAxion_TIDMAD(ax)
col = [220/255, 220/255, 220/255]
AxionPhoton.HaloscopesUniform_TIDMAD(ax, text_on=False, col=col)
col = [200/255, 200/255, 200/255]
AxionPhoton.Helioscopes(ax, text_on=False, col=col)
ax.text(1e-4, 1.5e-9, r"{\bf CAST}", fontsize=18, color="w", rotation=0, ha="center", va="top", clip_on=True, path_effects=line_background(1.5, "k"))
col = [160/255, 160/255, 160/255]
AxionPhoton.LSW_TIDMAD(ax, col=col)

AxionPhoton.ABRACADABRA_TIDMAD(ax, raw_ABRA_limit_file, denoised_fname=denoised_ABRA_limit_file, edgealpha=0, text_on=False)
AxionPhoton.ABRACADABRA_original(ax, col="pink", text_shift=[3, 0.18], text_on=False)

ax.legend(
    handles=[
        Patch(facecolor="red", edgecolor="k", label=r"ABRA TIDMAD raw (sampled)"),
        Patch(facecolor="#8F0021", edgecolor="k", label=r"ABRA TIDMAD denoised"),
        Patch(facecolor="pink", edgecolor="k", label=r"ABRA run 3"),
        Patch(facecolor=(120/255, 120/255, 120/255), edgecolor="k", label=r"SHAFT"),
        Patch(facecolor=(160/255, 160/255, 160/255), edgecolor="k", label=r"Light-shining-through-walls"),
        Patch(facecolor=(200/255, 200/255, 200/255), edgecolor="k", label=r"CAST"),
        Patch(facecolor=(220/255, 220/255, 220/255), edgecolor="k", label=r"Haloscopes"),
        Patch(facecolor=(240/255, 240/255, 240/255), edgecolor="k", label=r"Astrophysics"),
        Patch(facecolor="#F6C945", edgecolor="k", label=r"QCD axion"),
    ],
    loc="lower left",
    frameon=True,
    fontsize=11,
)
ax.set_title(r"Sampled axion-photon dark matter limits", fontsize=22, pad=14)

plt.xlim(1e-11, 1e-3)
MySaveFig(fig, fig_name)
print("wrote", fig_name + ".png", flush=True)
