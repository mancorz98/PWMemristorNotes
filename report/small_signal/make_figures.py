"""Figures for the Small-signal admittance and local activity section (report/small_signal/figures/), vector PDF.

    uv run report/small_signal/make_figures.py      (from the project root)

All data are calibrated and analysed with ours_2.py (lock-in over whole periods, first period dropped).
bias.pdf        bias grid: operating points, Re Y, Im Y and 2nd-harmonic distortion vs measured bias
loops.pdf       period-averaged biased I-V loops (0.2 V set amplitude), selected offsets and frequencies
loop_check.pdf  loop area per period vs pi |U1|^2 Im Y from the lock-in, files that never cross 0 V
amplitude.pdf   Re Y and Im Y vs measured amplitude |U1|, one column per frequency
one_pole.pdf    one-pole fit per bias: Re Y and Im Y vs f (data and fit), G, G + dG and dG vs bias
zero_bias.pdf   zero-offset series (1-200 Hz): Re Y and Im Y vs f per set amplitude
ramp_waveform.pdf  one period of RampUp and RampDown (10 Hz, 0.5 V), the analysed constant-voltage hold shaded
relaxation.pdf  conductance during the hold vs time, single-exponential tau vs hold length, start/end conductance
numbers.txt     the values quoted in the text
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import main
import ours
import ours_2

OUT = Path(__file__).parent / 'figures'
GRID = 'series_1797006040'  # the bias grid: offsets -1..1 V, amplitudes 0.1..1 V, 10/100/1000 Hz
ZERO = 'series_1796995732'  # zero-offset series: 1-200 Hz, 0.25-1.5 V
FREQ_C = {10.0: 'C0', 100.0: 'C1', 1000.0: 'C3'}


def bias_cmap(offs):
    cmap = plt.get_cmap('coolwarm')
    return {o: cmap((o - min(offs)) / (max(offs) - min(offs))) for o in offs}


def fig_bias(ss):
    g = ss[ss['series'] == GRID]
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.5), layout='constrained', sharex=True)
    for f, d in g.groupby('freq_Hz'):
        d = d.sort_values('V0')
        kw = dict(c=FREQ_C[f], marker='o', ms=4, lw=1.2, label=f'{f:g} Hz')
        axs[0, 0].plot(d['V0'], d['I0'] * 1e3, **kw)
        axs[0, 1].plot(d['V0'], d['ReY0'] * 1e3, **kw)
        axs[1, 0].plot(d['V0'], d['ImY0'] * 1e3, **kw)
        axs[1, 1].plot(d['V0'], d['HD2_I_min'] * 100, **kw)
    for ax in axs.flat:
        ax.axhline(0, c='k', lw=.5)
    axs[0, 0].set(ylabel=r'$I_0$ [mA]', title='(a) operating points')
    axs[0, 1].set(ylabel=r'Re $Y$ [mS]', title=r'(b) Re $Y$ ($A\to0$)')
    axs[1, 0].set(ylabel=r'Im $Y$ [mS]', title=r'(c) Im $Y$ ($A\to0$)')
    axs[1, 1].set(ylabel=r'$|I_2|/|I_1|$ [%]', title='(d) 2nd harmonic, smallest amplitude')
    for ax in axs[1]:
        ax.set_xlabel(r'measured bias $V_0$ [V]')
    axs[0, 0].legend(fontsize=8)
    fig.savefig(OUT / 'bias.pdf')
    plt.close(fig)


def fig_loops(res, cal):
    r = res[(res['series'] == GRID) & np.isclose(res['amp_V'], 0.2)]
    offs, freqs = [-0.75, -0.5, 0.0, 0.5, 0.75], [10.0, 100.0, 1000.0]
    fig, axs = plt.subplots(len(freqs), len(offs), figsize=(12, 7), layout='constrained')
    for i, f in enumerate(freqs):
        for j, o in enumerate(offs):
            ax = axs[i, j]
            x = r[(r['freq_Hz'] == f) & (r['offset_V'] == o)].iloc[0]
            raw = pd.read_csv(ours_2.DATA_DIR / x['device'] / x['file'], index_col=0)
            df = ours.calibrate(raw, cal)
            U, I = ours_2.period_average(df, f)
            area = ours_2.loop_area(U, I)
            c = 'C0' if area > 0 else 'C3'
            ax.plot(np.r_[U, U[:1]], np.r_[I, I[:1]] * 1e3, c=c, lw=1.2)
            k = int(np.argmax(U))
            ax.annotate('', xy=(U[(k + 8) % len(U)], I[(k + 8) % len(U)] * 1e3), xytext=(U[k], I[k] * 1e3),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.2))
            ax.text(.04, .96, rf'$\oint i\,dv$ = {area * 1e3:+.2f} mW', transform=ax.transAxes, va='top', fontsize=7)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f'offset {o:+g} V', fontsize=10)
            if j == 0:
                ax.set_ylabel(f'{f:g} Hz\n' + r'$i_m$ [mA]', fontsize=9)
            if i == len(freqs) - 1:
                ax.set_xlabel(r'$v_m$ [V]', fontsize=9)
    fig.savefig(OUT / 'loops.pdf')
    plt.close(fig)


def loop_check(res, cal):
    """Loop area per period against pi |U1|^2 Im Y for every unclipped file whose voltage stays on one side of 0."""
    r = res[(res['offset_V'].abs() > res['amp_V'] + 0.05) & (res['frac_at_limit'] <= ours_2.CLIP_FRAC) & ~res['dead']]
    rows = []
    for x in r.itertuples():
        raw = pd.read_csv(ours_2.DATA_DIR / x.device / x.file, index_col=0)
        df = ours.calibrate(raw, cal)
        U, I = ours_2.period_average(df, x.freq_Hz)
        rows.append({'area': ours_2.loop_area(U, I), 'pred': np.pi * x.U1 ** 2 * complex(x.Y).imag,
                     'offset_V': x.offset_V, 'freq_Hz': x.freq_Hz})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(4.6, 4), layout='constrained')
    for sign, c, lab in ((1, 'C0', 'clockwise (Im Y > 0)'), (-1, 'C3', 'counter-clockwise (Im Y < 0)')):
        s = d[np.sign(d['area']) == sign]
        ax.loglog(s['pred'].abs() * 1e3, s['area'].abs() * 1e3, 'o', ms=3.5, c=c, label=lab)
    lim = [d[['area', 'pred']].abs().min().min() * 1e3 / 2, d[['area', 'pred']].abs().max().max() * 1e3 * 2]
    ax.loglog(lim, lim, 'k-', lw=.6)
    ax.set(xlabel=r'$\pi\,|U_1|^2\,|\mathrm{Im}\,Y|$ [mW]', ylabel=r'$|\oint i_m\,dv_m|$ per period [mW]')
    ax.legend(fontsize=7)
    fig.savefig(OUT / 'loop_check.pdf')
    plt.close(fig)
    return d


def fig_amplitude(res):
    r = res[(res['series'] == GRID) & ~res['dead']]
    offs = sorted(r['offset_V'].unique())
    col = bias_cmap(offs)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), layout='constrained', sharex=True)
    for j, f in enumerate([10.0, 100.0, 1000.0]):
        for o in offs:
            g = r[(r['freq_Hz'] == f) & (r['offset_V'] == o)].sort_values('U1')
            clip = g['frac_at_limit'] > ours_2.CLIP_FRAC
            for i, c in enumerate(('ReY', 'ImY')):
                ax = axs[i, j]
                ax.plot(g['U1'], g[c] * 1e3, '-', c=col[o], lw=.8)
                ax.plot(g['U1'][~clip], g[c][~clip] * 1e3, 'o', c=col[o], ms=3.5,
                        label=f'{o:+g} V' if i == 0 and j == 0 else None)
                ax.plot(g['U1'][clip], g[c][clip] * 1e3, 'o', c=col[o], ms=3.5, mfc='none')
        axs[0, j].set_title(f'{f:g} Hz')
        axs[1, j].set_xlabel(r'measured amplitude $|U_1|$ [V]')
        for ax in axs[:, j]:
            ax.axhline(0, c='k', lw=.5)
            ax.axvline(ours_2.SMALL_V, c='gray', ls=':', lw=.8)
    axs[0, 0].set_ylabel(r'Re $Y$ [mS]')
    axs[1, 0].set_ylabel(r'Im $Y$ [mS]')
    axs[0, 0].legend(fontsize=6.5, ncols=2, title='offset', title_fontsize=7)
    fig.savefig(OUT / 'amplitude.pdf')
    plt.close(fig)


def fig_one_pole(ss, fits):
    fits = fits[fits['series'] == GRID].sort_values('V0')
    col = bias_cmap(sorted(fits['offset_V']))
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for fr in fits.itertuples():
        g = ss[(ss['series'] == GRID) & (ss['offset_V'] == fr.offset_V)].sort_values('freq_Hz')
        c = col[fr.offset_V]
        mk = dict(marker='o', ls='none', ms=5, c=c, mfc='none' if fr.tau_at_bound else c)
        f = np.logspace(1, 3, 100)
        Yf = fr.G + fr.dG / (1 + 2j * np.pi * f * fr.tau)
        for ax, data, fit in ((axs[0, 0], g['ReY0'], Yf.real), (axs[0, 1], g['ImY0'], Yf.imag)):
            ax.plot(g['freq_Hz'], data * 1e3, **mk, label=f'{fr.V0:+.2f} V')
            if not fr.tau_at_bound:
                ax.plot(f, fit * 1e3, '-', c=c, lw=1)
    for ax in axs[0]:
        ax.set(xscale='log', xlabel='$f$ [Hz]')
        ax.axhline(0, c='k', lw=.5)
    axs[0, 0].set(ylabel=r'Re $Y$ [mS]', title='(a) Re $Y$: data (markers) and fit (lines)')
    axs[0, 1].set(ylabel=r'Im $Y$ [mS]', title='(b) Im $Y$: data (markers) and fit (lines)')
    axs[0, 0].legend(fontsize=6.5, ncols=2, title=r'$V_0$ (hollow: no pole in band)', title_fontsize=7)
    ok, bad = fits[~fits['tau_at_bound']], fits[fits['tau_at_bound']]
    axs[1, 0].plot(ok['V0'], ok['G'] * 1e3, 'o-', label=r'$G$ (state frozen, $f\to\infty$)')
    axs[1, 0].plot(ok['V0'], ok['DC_G'] * 1e3, '^-', label=r'$G+\Delta G$ (state follows, $f\to0$)')
    axs[1, 0].plot(bad['V0'], bad['G'] * 1e3, 'o', c='gray', mfc='none', label='no pole in band')
    axs[1, 0].set(ylabel='[mS]', title='(c) conductance limits of the fit')
    axs[1, 0].legend(fontsize=7)
    axs[1, 1].bar(ok['V0'], ok['dG'] * 1e3, width=.15, color=np.where(ok['dG'] > 0, 'C3', 'C0'))
    for x in ok.itertuples():
        axs[1, 1].annotate(f'{x.tau * 1e3:.1f} ms', (x.V0, x.dG * 1e3), textcoords='offset points',
                           xytext=(0, 4 if x.dG > 0 else -11), ha='center', fontsize=7)
    axs[1, 1].axhline(0, c='k', lw=.5)
    axs[1, 1].set(ylabel=r'$\Delta G$ [mS]', title=r'(d) state contribution $\Delta G$ (label: $\tau$)',
                  ylim=(ok['dG'].min() * 1e3 * 1.4, ok['dG'].max() * 1e3 * 1.15))
    for ax in axs[1]:
        ax.set(xlabel=r'measured bias $V_0$ [V]', xlim=(-1.05, 1.0))
    fig.savefig(OUT / 'one_pole.pdf')
    plt.close(fig)


def fig_zero_bias(res):
    r = res[(res['series'] == ZERO) & (res['frac_at_limit'] <= ours_2.CLIP_FRAC)]
    amps = sorted(r['amp_V'].unique())
    cmap = plt.get_cmap('viridis')
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    for k, a in enumerate(amps):
        g = r[r['amp_V'] == a].sort_values('freq_Hz')
        c = cmap(k / max(len(amps) - 1, 1))
        axs[0].plot(g['freq_Hz'], g['ReY'] * 1e3, 'o-', c=c, ms=3.5, label=f'{a:g} V')
        axs[1].plot(g['freq_Hz'], g['ImY'] * 1e3, 'o-', c=c, ms=3.5)
    axs[0].set(ylabel=r'Re $Y$ [mS]', title='(a) Re $Y$, $V_0=0$')
    axs[1].set(ylabel=r'Im $Y$ [mS]', title='(b) Im $Y$, $V_0=0$')
    axs[1].axhline(0, c='k', lw=.5)
    for ax in axs:
        ax.set(xscale='log', xlabel='$f$ [Hz]')
    axs[0].legend(fontsize=7, title='set amplitude', title_fontsize=7)
    fig.savefig(OUT / 'zero_bias.pdf')
    plt.close(fig)


RAMP = 'series_1796998340'  # ramp series of the same device, about two hours before the bias grid


def fig_ramp_waveform(cal):
    """One period-averaged cycle of RampUp and RampDown at 10 Hz, 0.5 V: voltage and current, hold shaded."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 5), layout='constrained', sharex=True)
    for j, wave in enumerate(('RampUp', 'RampDown')):
        f = sorted(ours_2.DATA_DIR.glob(f'mem0_0/tia_10.0_0.5_0.0_{wave}_*.csv'))[0]
        raw = pd.read_csv(f, index_col=0)
        df = ours.calibrate(raw, cal)
        n = int(round(1 / (10.0 * raw['t'].diff().median())))
        U, I = ours_2.period_average(df, 10.0, n_bins=n)
        t = np.arange(n) / (n * 10.0) * 1e3
        idx = ours_2.hold_indices(wave.lower(), n)
        axs[0, j].plot(t, U, c=main.C_U)
        axs[1, j].plot(t, I * 1e3, c=main.C_I)
        for ax in axs[:, j]:
            ax.axvspan(t[idx[0]], t[idx[-1]], color='gold', alpha=.25, lw=0)
        axs[0, j].set_title(f'({"ab"[j]}) {wave}, 10 Hz, 0.5 V set (shaded: analysed hold)')
        axs[1, j].set_xlabel('time in period [ms]')
    axs[0, 0].set_ylabel(r'$v_m$ [V]')
    axs[1, 0].set_ylabel(r'$i_m$ [mA]')
    fig.savefig(OUT / 'ramp_waveform.pdf')
    plt.close(fig)


def fig_relaxation(ramps, curves):
    r = ramps[ramps['series'] == RAMP]
    freqs = sorted(r['freq_Hz'].unique())
    cmap = plt.get_cmap('plasma')
    col = {f: cmap(i / len(freqs)) for i, f in enumerate(freqs)}
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), layout='constrained')
    for ax, wave, lab in ((axs[0, 0], 'rampup', '(a) after the ramp up (RampUp)'),
                          (axs[0, 1], 'rampdown', '(b) after the jump from $-A$ (RampDown)')):
        for x in r[(r['wave'] == wave) & np.isclose(r['amp_V'], .5)].sort_values('freq_Hz').itertuples():
            t, G = curves[x.file]
            ax.plot(t[1:] * 1e3, G[1:] * 1e3, c=col[x.freq_Hz], lw=1.3, label=f'{x.freq_Hz:g} Hz')
        ax.set(xscale='log', xlabel='time in hold [ms]', ylabel=r'$i_m/v_m$ [mS]',
               title=lab + r', hold at $+0.46\,$V')
    axs[0, 0].legend(fontsize=7, ncols=3, title='drive frequency', title_fontsize=7)
    axs[0, 1].sharey(axs[0, 0])
    ax = axs[1, 0]
    amp_c = {0.25: 'C0', 0.5: 'C1', 0.75: 'C3'}
    for (amp, wave), d in r.groupby(['amp_V', 'wave']):
        d = d.sort_values('hold_s')
        ok = d['tau1_resolved'] & (d['rms1'] < .1)
        m = 'o' if wave == 'rampup' else 's'
        ax.loglog(d['hold_s'][ok] * 1e3, d['tau1'][ok] * 1e3, m + ('-' if wave == 'rampdown' else '--'), c=amp_c[amp],
                  ms=5, mfc=amp_c[amp] if wave == 'rampdown' else 'none',
                  label=f'{d["U_hold"].mean():+.2f} V, {wave}')
    h = np.array([2, 600])
    ax.loglog(h, h, 'k:', lw=.8, label=r'$\tau$ = hold length')
    ax.set(xlabel='hold length [ms]', ylabel=r'single-exponential $\tau$ [ms]',
           title=r'(c) fitted $\tau$ vs observation window')
    ax.legend(fontsize=6.5)
    ax = axs[1, 1]
    for (amp, wave), d in r.groupby(['amp_V', 'wave']):
        d = d.sort_values('hold_s')
        m = 'o' if wave == 'rampup' else 's'
        ax.semilogx(d['hold_s'] * 1e3, d['G_start'] * 1e3, m + ':', c=amp_c[amp], ms=4,
                    mfc=amp_c[amp] if wave == 'rampdown' else 'none')
        ax.semilogx(d['hold_s'] * 1e3, d['G_end'] * 1e3, m + '-', c=amp_c[amp], ms=4,
                    mfc=amp_c[amp] if wave == 'rampdown' else 'none')
    ax.set(xlabel='hold length [ms]', ylabel=r'$i_m/v_m$ [mS]',
           title='(d) conductance at the start (dotted) and end (solid) of the hold')
    fig.savefig(OUT / 'relaxation.pdf')
    plt.close(fig)
    return r


if __name__ == '__main__':
    os.chdir(ROOT)  # ours.py and ours_2.py read the calibration and data relative to the project root
    OUT.mkdir(parents=True, exist_ok=True)
    plt.style.use(['science', 'no-latex'])
    plt.rcParams.update({'axes.grid': True, 'grid.alpha': .25, 'font.size': 10})
    _, cal = ours.read_calibration()
    res = ours_2.analyse(cal=cal)
    ss = ours_2.small_signal(res)
    fits = ours_2.fit_bias(ss)
    slope = ours_2.dc_slope(ss)
    fig_bias(ss)
    fig_loops(res, cal)
    chk = loop_check(res, cal)
    fig_amplitude(res)
    fig_one_pole(ss, fits)
    fig_zero_bias(res)
    ramps, curves = ours_2.analyse_ramps(cal=cal)
    fig_ramp_waveform(cal)
    rr = fig_relaxation(ramps, curves)

    grid = res[res['series'] == GRID]
    used = grid[(grid['frac_at_limit'] <= ours_2.CLIP_FRAC) & ~grid['dead']]
    g = ss[ss['series'] == GRID]
    rel = (chk['area'] - chk['pred']).abs() / chk['pred'].abs()
    with open(OUT / 'numbers.txt', 'w') as fh:
        p = lambda *a: print(*a, file=fh)
        dead = grid[grid['dead']]
        p(f'grid files {len(grid)}, clipped {(grid["frac_at_limit"] > ours_2.CLIP_FRAC).sum()}, '
          f'not conducting {len(dead)} (|Y| {dead["Y"].apply(abs).min() * 1e3:.1f}-{dead["Y"].apply(abs).max() * 1e3:.1f} mS, '
          f'offsets {sorted(dead["offset_V"])}, amp {sorted(set(dead["amp_V"]))}), used {len(used)}')
        p(f'drift between halves: median {used["Y_drift"].median():.3f}, max {used["Y_drift"].max():.3f}, '
          f'>10% {(used["Y_drift"] > .1).sum()}')
        p(f'U1 at 0.1 V set: {grid.loc[np.isclose(grid["amp_V"], .1), "U1"].min():.3f}-'
          f'{grid.loc[np.isclose(grid["amp_V"], .1), "U1"].max():.3f} V')
        p(f'Re Y < 0 in files: {(res["ReY"] < 0).sum()} of {len(res)}; Re Y0 < 0: {(g["ReY0"] < 0).sum()} of {len(g)}; '
          f'min Re Y0 {g["ReY0"].min() * 1e3:.1f} mS')
        p(f'min Re[Y(V0)-Y(0)] over V0 != 0: {g.loc[g["offset_V"] != 0, "dReY0"].min() * 1e3:.1f} mS')
        p(f'min dI0/dV0 (grid): {slope.loc[slope["series"] == GRID, "dIdV"].min() * 1e3:.1f} mS')
        p(f'loop check: n {len(chk)}, corr {np.corrcoef(chk["area"], chk["pred"])[0, 1]:.6f}, '
          f'median rel diff {rel.median():.4f}, share within 2% {(rel < .02).mean():.2f}')
        p(g.pivot_table(index='offset_V', columns='freq_Hz', values=['V0', 'ReY0', 'ImY0', 'HD2_I_min']).round(4).to_string())
        p(fits.round(4).to_string())
        z = res[(res['series'] == ZERO) & (res['frac_at_limit'] <= ours_2.CLIP_FRAC)]
        p(f'zero-offset series: {len(z)} files, Re Y {z["ReY"].min() * 1e3:.0f}-{z["ReY"].max() * 1e3:.0f} mS, '
          f'Im Y {z["ImY"].min() * 1e3:.1f}-{z["ImY"].max() * 1e3:.1f} mS')
        cols = ['series', 'wave', 'freq_Hz', 'amp_V', 'U_hold', 'U_hold_sag', 'G_start', 'G_end', 'hold_s', 'tau1',
                'tau1_resolved', 'rms1', 'tauS', 'beta', 'rmsS', 'frac_at_limit']
        p('ramps (all series):')
        p(ramps[cols].round(4).to_string())
    print('figures in', OUT)
