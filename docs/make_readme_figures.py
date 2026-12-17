"""
Regenerate the README figures from the README example (run from the
repository root):

    python docs/make_readme_figures.py

Writes image/wshed_plot_outputexample.png, image/example_storm.png and
image/example_hydrograph.png.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / 'src'))
warnings.filterwarnings('ignore')

from hydrocivil import RainStorm, RiverBasin, loss, transform  # noqa: E402
from hydrocivil.data import load_example_data  # noqa: E402

IMAGES = ROOT / 'image'
# Chart style: recessive axes, light grid, fixed categorical order
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
BLUE, ORANGE = '#257de0', '#f47230'
STYLE = {
    'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'legend.frameon': False,
}
SAVE = {'dpi': 150, 'bbox_inches': 'tight'}


def main():
    # ----------------------------- README example ----------------------------- #
    basin, rnetwork, dem, cn = load_example_data()
    wshed = RiverBasin(fid='Example', basin=basin, dem=dem, rivers=rnetwork,
                       lulc=cn)
    wshed.compute_params()

    storm = RainStorm('SCS_I24', timestep=0.5, rain24=100)
    storm.fit(ref_pgauge='Grunsky')
    storm.compute(target_duration=24)

    wshed.loss = loss.SCS(amc='III')
    wshed.transform = transform.SCS()
    results = wshed.run(storm)

    # --------------------------------- Basin ---------------------------------- #
    wshed.plot()
    plt.savefig(IMAGES / 'wshed_plot_outputexample.png', **SAVE)
    plt.close('all')

    with plt.rc_context(STYLE):
        effective, total, qpeak, tpeak = charts(storm, results)
    print(f'qpeak {qpeak:.1f} m3/s at {tpeak} hr; effective {effective:.2f} '
          f'mm of {total:.1f} mm')


def charts(storm, results):

    # ------------------- Storm: effective rainfall + losses ------------------- #
    dt = storm.timestep
    rain = results.sel(time=slice(dt, 24))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    left = rain.time.values - dt
    ax.bar(left, rain.pr_eff, width=dt, align='edge', color=BLUE,
           edgecolor='white', linewidth=1, label='Effective rainfall')
    ax.bar(left, rain.loss, width=dt, align='edge', bottom=rain.pr_eff,
           color=ORANGE, edgecolor='white', linewidth=1,
           label='Losses (SCS, AMC III)')
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel('Time (hr)')
    ax.set_ylabel('Rainfall intensity (mm/hr)')
    total = float((rain.pr * dt).sum())
    effective = float((rain.pr_eff * dt).sum())
    ax.set_title(f'SCS type I storm: {total:.0f} mm in 24 hr, '
                 f'{effective:.1f} mm effective', loc='left')
    ax.legend(loc='upper left')
    fig.savefig(IMAGES / 'example_storm.png', **SAVE)
    plt.close(fig)

    # ------------------------------ Hydrograph -------------------------------- #
    q = results.q
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(q.time, q, color=BLUE, linewidth=2)
    tpeak = float(q.idxmax('time'))
    qpeak = float(q.max())
    ax.plot([tpeak], [qpeak], 'o', color=BLUE, markersize=6,
            markeredgecolor='white', markeredgewidth=2)
    ax.annotate(f'{qpeak:.0f} m³/s at {tpeak:g} hr', (tpeak, qpeak),
                xytext=(10, 8), textcoords='offset points', color=INK,
                va='bottom')
    ax.set_xlim(0, float(q.time.max()))
    ax.set_ylim(0, qpeak * 1.2)
    ax.set_xlabel('Time (hr)')
    ax.set_ylabel('Streamflow (m³/s)')
    ax.set_title('Flood hydrograph (SCS losses + SCS unit hydrograph)',
                 loc='left')
    fig.savefig(IMAGES / 'example_hydrograph.png', **SAVE)
    plt.close(fig)
    return effective, total, qpeak, tpeak


if __name__ == '__main__':
    main()
