"""Figures for the Measurements section (report/measurements/figures/).

    uv run report/measurements/make_figures.py      (from the project root)

loops.png      mean-period I-V loops: amplitude series at 1 Hz, frequency series at 1.25 V
conduction.png log-log |I|-|U| of the mean period per polarity
stability.png  loop area and low-bias HRS/LRS per cycle (transient and settling)
All data are calibrated (ours.read_measurement applies the shunt-path calibration).
compare_1Hz.pdf amplitude series at 1 Hz, vector, report layout of plots/ours/compare_1Hz.png
calibration.png, overview.png, dashboard_20Hz_1V5.png   copied from plots/ours/ (run ours.py first)
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import main
import ours

OUT = Path(__file__).parent / 'figures'
PLOTS = ROOT / 'plots' / 'ours'


def loops():
    files = {ours.parse_name(f)['start']: f for f in ours.scan()}
    meta = [(ours.parse_name(f), f) for f in files.values()]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')

    # (a, b) 1 Hz sine, one file per amplitude (the last one if repeated): low and high amplitudes
    sel = {}
    for m, f in meta:
        if m['freq_Hz'] == 1.0 and m['wave'] == 'sine':
            sel[m['amp_V']] = f
    cmap = plt.get_cmap('viridis')
    amps = sorted(sel)
    for k, a in enumerate(amps):
        mp = main.mean_period(ours.read_measurement(sel[a], CAL))
        ax = axs[0] if a < 1 else axs[1]
        ax.plot(mp['U'], mp['I'], c=cmap(k / (len(amps) - 1)), lw=1.2, label=f'{a:g} V')
    axs[0].set(xlabel=r'$v_m$ [V]', ylabel=r'$i_m$ [A]', title='(a) 1 Hz sine, set amplitude 0.2-0.9 V')
    axs[1].set(xlabel=r'$v_m$ [V]', ylabel=r'$i_m$ [A]', title='(b) 1 Hz sine, set amplitude 1.2-1.5 V')
    axs[0].legend(fontsize=6.5, ncol=2, loc='upper left')
    axs[1].legend(fontsize=6.5, loc='upper left')

    # (b) 1.25 V sine, frequency series (first file of each frequency)
    sel = {}
    for m, f in meta:
        if m['amp_V'] == 1.25 and m['wave'] == 'sine' and m['freq_Hz'] not in sel:
            sel[m['freq_Hz']] = f
    cmap = plt.get_cmap('plasma')
    freqs = sorted(sel)
    for k, fr in enumerate(freqs):
        mp = main.mean_period(ours.read_measurement(sel[fr], CAL))
        axs[2].plot(mp['U'], mp['I'], c=cmap(k / len(freqs)), lw=1.2, label=f'{fr:g} Hz')
    axs[2].set(xlabel=r'$v_m$ [V]', ylabel=r'$i_m$ [A]', title='(c) 1.25 V sine, frequency')
    axs[2].legend(fontsize=6.5, loc='upper left')
    for ax in axs:
        ax.axhline(0, c='k', lw=.4)
        ax.axvline(0, c='k', lw=.4)
    fig.savefig(OUT / 'loops.png', dpi=200)
    plt.close(fig)


def conduction():
    """log|I| vs log|U| of the mean period (1 Hz sine) per polarity, with ohmic (1) and slope-2 guides."""
    sel = {}
    for f in ours.scan():
        m = ours.parse_name(f)
        if m['freq_Hz'] == 1.0 and m['wave'] == 'sine' and m['amp_V'] in (0.3, 0.5, 0.9, 1.5):
            sel[m['amp_V']] = f
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6), layout='constrained', sharey=True)
    cmap = plt.get_cmap('viridis')
    for k, a in enumerate(sorted(sel)):
        mp = main.mean_period(ours.read_measurement(sel[a], CAL))
        for ax, sign in zip(axs, (1, -1)):
            d = mp[(sign * mp['U'] > 0.02) & (sign * mp['I'] > 0)]
            ax.loglog(d['U'].abs(), d['I'].abs(), '.', ms=1.5, c=cmap(k / (len(sel) - 1)), label=f'{a:g} V')
    for ax, t in zip(axs, ('(a) $v_m>0$', '(b) $v_m<0$')):
        u = np.array([0.03, 1.3])
        ax.loglog(u, 0.25 * u, 'k--', lw=.8, label='slope 1')
        ax.loglog(u, 0.6 * u ** 2, 'k:', lw=.8, label='slope 2')
        ax.set(xlabel=r'$|v_m|$ [V]', title=f'{t}, 1 Hz sine, mean period')
    axs[0].set_ylabel(r'$|i_m|$ [A]')
    axs[0].legend(fontsize=7, markerscale=5)
    fig.savefig(OUT / 'conduction.png', dpi=200)
    plt.close(fig)


def stability():
    """Loop area and low-bias HRS/LRS per cycle for three recordings: first-cycle transient and settling."""
    picks = ['tia_1.0_0.5_Sine_1796396461', 'tia_1.0_1.5_Sine_1796393063', 'tia_20.0_1.5_Sine_1796394533']
    picks = [f for f in ours.scan() if f.stem in picks]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained')
    for k, f in enumerate(picks):
        m = ours.parse_name(f)
        df = ours.read_measurement(f, CAL)
        lab = f"{m['freq_Hz']:g} Hz, {m['amp_V']:g} V"
        a = main.loop_area(df)
        axs[0].semilogy(a.index + 1, a.values, '.-', ms=2, lw=.6, c=f'C{k}', label=lab)
        st = main.read_states_per_cycle(df)
        axs[1].plot(st.index + 1, st['HRS'], '-', lw=1, c=f'C{k}', label=lab + ' HRS')
        axs[1].plot(st.index + 1, st['LRS'], '--', lw=1, c=f'C{k}', label=lab + ' LRS')
    axs[0].set(xlabel='cycle', ylabel=r'$A$ [W]', title=r'(a) loop area per cycle')
    axs[1].set(xlabel='cycle', ylabel=r'$R$ at $|v_m|\leq 0.12$ V [$\Omega$]', title='(b) low-bias resistance per cycle')
    axs[0].legend(fontsize=7)
    axs[1].legend(fontsize=6, ncol=1)
    fig.savefig(OUT / 'stability.png', dpi=200)
    plt.close(fig)


def compare_1hz():
    """Report version of plots/ours/compare_1Hz.png as vector PDF: one row per set amplitude, columns loops,
    loop area, conductance at the voltage peaks and low-bias HRS/LRS per cycle. Wide panels, large fonts,
    units in the column titles, x labels on the bottom row only."""
    meta = {f: ours.parse_name(f) for f in ours.scan()}
    files = {f: m for f, m in meta.items() if m['freq_Hz'] == 1.0}
    amps = sorted({m['amp_V'] for m in files.values()})
    titles = [r'$i_m$ [A] vs $v_m$ [V]', r'loop area $A$ [W]', r'$i_m/v_m$ at $\pm$peak [S]',
              r'$R_{HRS}$, $R_{LRS}$ [$\Omega$]']
    with plt.rc_context({'font.size': 17, 'axes.titlesize': 19, 'legend.fontsize': 13}):
        fig, axes = plt.subplots(len(amps), 4, figsize=(16, 1.6 * len(amps) + 1), squeeze=False)
        for col in (1, 2, 3):  # the per-cycle columns share the cycle axis
            for ax in axes[1:, col]:
                ax.sharex(axes[0, col])
        for r, (row, amp) in enumerate(zip(axes, amps)):
            group = sorted((f for f, m in files.items() if m['amp_V'] == amp), key=lambda f: files[f]['start'])
            for k, f in enumerate(group):
                df = ours.read_measurement(f, CAL)
                c = ours.WAVE_COLORS['sine'][k % 4]
                lab = f'run {k + 1}'
                for cyc, d in df.groupby('cycle'):
                    row[0].plot(d['U'], d['I'], lw=1.6 if cyc == df['cycle'].max() else .5,
                                alpha=1 if cyc == df['cycle'].max() else .3, c=c)
                a = main.loop_area(df)
                row[0].plot([], [], c=c, lw=1.6, label=lab)
                row[1].plot(a.index + 1, a, '-', lw=1.6, c=c)
                gp = main.peak_conductance(df)
                row[2].plot(gp.index + 1, gp['pos'], '-', lw=1.6, c=c)
                row[2].plot(gp.index + 1, gp['neg'], '--', lw=1.6, c=c)
                st = main.read_states_per_cycle(df)
                row[3].plot(st.index + 1, st['HRS'], '-', lw=1.6, c=c)
                row[3].plot(st.index + 1, st['LRS'], '--', lw=1.6, c=c)
            if len(group) > 1:
                row[0].legend(loc='lower right', handlelength=1.2)
            row[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, symmetric=True))
            row[0].text(.04, .93, f'{amp:g} V', transform=row[0].transAxes, va='top', fontweight='bold')
            for ax in row:
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
                ax.tick_params(labelsize=14)
                if r < len(amps) - 1 and ax is not row[0]:
                    ax.tick_params(labelbottom=False)
        for ax, t in zip(axes[0], titles):
            ax.set_title(t)
        for ax, xl in zip(axes[-1], (r'$v_m$ [V]', 'cycle', 'cycle', 'cycle')):
            ax.set_xlabel(xl)
        fig.tight_layout(h_pad=.6, w_pad=1.2)
        fig.savefig(OUT / 'compare_1Hz.pdf')
        plt.close(fig)


if __name__ == '__main__':
    import os
    os.chdir(ROOT)  # ours.py reads the calibration and data relative to the project root
    OUT.mkdir(parents=True, exist_ok=True)
    _, CAL = ours.read_calibration()
    loops()
    conduction()
    stability()
    shutil.copy(PLOTS / 'calibration.png', OUT / 'calibration.png')
    shutil.copy(PLOTS / 'overview.png', OUT / 'overview.png')
    compare_1hz()
    shutil.copy(PLOTS / 'mem0_0' / 'tia_20.0_1.5_Sine_1796394533.png', OUT / 'dashboard_20Hz_1V5.png')
    print('figures in', OUT)
