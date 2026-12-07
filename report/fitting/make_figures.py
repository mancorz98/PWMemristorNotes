"""Figures for the Model fitting section (report/fitting/figures/), all vector PDF.

    uv run report/fitting/make_figures.py      (from the project root)

Reads the fit results in theoretical_models/fit_results/ (calibrated data, see fit_models.jl):
fit_examples.pdf   mean period: measured vs Memdiode, Yakopcic, GMMS (per-file average-period fits)
errors.pdf         current and loop-area errors per model, per-file fits, trusted fits only
long_run.pdf       per-file 120-cycle Memdiode fit: first/last cycles and loop area per cycle
subsets.pdf        shared-parameter fits on sets of files: final loss per model, consecutive vs random sets
memdiode_params.pdf  Memdiode parameters across the 17 sets (violin + swarm), position inside the search range
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'theoretical_models' / 'fit_results'
OUT = Path(__file__).parent / 'figures'
STEP_OK = 0.01  # a fit is trusted when fixed-step and adaptive solutions differ by less than 1 % (rms, relative)
MODELS = ['Memdiode', 'Yakopcic', 'GMMS', 'Generic', 'JART1b', 'JART1b_flipped', 'Stanford']
COL = {m: f'C{i}' for i, m in enumerate(MODELS)}

plt.style.use(['science', 'no-latex'])
plt.rcParams.update({'axes.grid': True, 'grid.alpha': .25, 'font.size': 10, 'savefig.bbox': 'tight'})


def mean_period_sim(run, stem, model):
    """Last period of an average-period fit (the scored one): t, U, I_meas, I_model."""
    d = pd.read_csv(RES / run / stem / model / f'sim_{stem}.csv')
    return d.iloc[-101:]


def fit_examples():
    cases = [('tia_1.0_0.5_Sine_1796396461', '1 Hz, 0.5 V'), ('tia_1.0_1.25_Sine_1796393370', '1 Hz, 1.25 V'),
             ('tia_20.0_1.5_Sine_1796394533', '20 Hz, 1.5 V')]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout='constrained')
    for ax, (stem, title) in zip(axs, cases):
        d = mean_period_sim('avg_period', stem, 'Memdiode')
        ax.plot(d['U'], d['I_meas'], c='k', lw=2.2, label='measured')
        for m, ls in (('Memdiode', '-'), ('Yakopcic', '--'), ('GMMS', ':')):
            d = mean_period_sim('avg_period', stem, m)
            ax.plot(d['U'], d['I_model'], ls, c=COL[m], lw=1.3, label=m)
        ax.set(xlabel=r'$v_m$ [V]', title=title)
    axs[0].set_ylabel(r'$i_m$ [A]')
    axs[0].legend(fontsize=8)
    fig.savefig(OUT / 'fit_examples.pdf')
    plt.close(fig)


def errors():
    pf = pd.read_csv(RES / 'per_file' / 'errors_all.csv')
    av = pd.read_csv(RES / 'avg_period' / 'errors_all.csv')
    pf, av = pf[pf['nrmse_step_check'] < STEP_OK], av[av['nrmse_step_check'] < STEP_OK]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained')
    x = np.arange(len(MODELS))
    for ax, (cp, ca), yl in zip(axs, (('nrmse_all', 'nrmse_fit'), ('area_err_all', 'area_err_fit')),
                                ('current error (NRMSE)', 'loop-area error (relative)')):
        for dx, df, col, lab in ((-.18, pf, cp, '120 cycles'), (.18, av, ca, 'mean period')):
            data = [df.loc[df['model'] == m, col].dropna() for m in MODELS]
            b = ax.boxplot(data, positions=x + dx, widths=.3, patch_artist=True, showfliers=False)
            for p in b['boxes']:
                p.set(facecolor='C0' if dx < 0 else 'C1', alpha=.55)
            for med in b['medians']:
                med.set(color='k')
            ax.plot([], [], 's', c='C0' if dx < 0 else 'C1', alpha=.55, label=lab)
        ax.set(xticks=x, yscale='log', ylabel=yl)
        ax.set_xticklabels(MODELS, rotation=25)
    axs[0].legend(fontsize=8)
    fig.savefig(OUT / 'errors.pdf')
    plt.close(fig)


def long_run():
    stem = 'tia_1.0_1.5_Sine_1796393063'
    d = pd.read_csv(RES / 'per_file' / stem / 'Memdiode' / f'sim_{stem}.csv')
    per = 100
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), layout='constrained')
    for ax, sl, t in ((axs[0], slice(0, 3 * per + 1), '(a) cycles 1-3'),
                      (axs[1], slice(len(d) - 3 * per - 1, len(d)), '(b) cycles 118-120')):
        s = d.iloc[sl]
        ax.plot(s['t'], s['I_meas'], c='k', lw=1.6, label='measured')
        ax.plot(s['t'], s['I_model'], c=COL['Memdiode'], lw=1.2, label='Memdiode')
        ax.set(xlabel='t [s]', title=t)
    axs[0].set_ylabel(r'$i_m$ [A]')
    axs[0].legend(fontsize=8)

    def areas(I):
        U = d['U'].to_numpy()
        return [abs(np.trapezoid(I[c * per:(c + 1) * per + 1], U[c * per:(c + 1) * per + 1]))
                for c in range((len(d) - 1) // per)]
    am, as_ = areas(d['I_meas'].to_numpy()), areas(d['I_model'].to_numpy())
    c = np.arange(1, len(am) + 1)
    axs[2].plot(c, am, 'k.-', ms=3, lw=.8, label='measured')
    axs[2].plot(c, as_, '.-', c=COL['Memdiode'], ms=3, lw=.8, label='Memdiode')
    axs[2].axvspan(.5, 20.5, color='C1', alpha=.12, label='fitted cycles')
    axs[2].set(xlabel='cycle', ylabel=r'$A$ [W]', title='(c) loop area per cycle', yscale='log')
    axs[2].legend(fontsize=8)
    fig.savefig(OUT / 'long_run.pdf')
    plt.close(fig)


def subsets():
    rows = []
    for f in sorted((RES / 'avg_subsets').glob('*_[0-9][0-9]/*/summary.csv')):
        s = pd.read_csv(f)
        loss = pd.read_csv(f.parent / 'loss.csv').set_index('stage')['loss']['final']
        ok = bool((s['nrmse_step_check'] < STEP_OK).all())
        rows.append({'set': f.parent.parent.name, 'model': f.parent.name, 'loss': loss, 'ok': ok})
    d = pd.DataFrame(rows)
    d['time'] = d['set'].str.startswith('time')
    fig, ax = plt.subplots(figsize=(8, 3.6), layout='constrained')
    rng = np.random.default_rng(0)
    for i, m in enumerate(MODELS):
        for dx, tm, c in ((-.18, True, 'C1'), (.18, False, 'C0')):
            g = d[(d['model'] == m) & (d['time'] == tm)]
            x = i + dx + rng.uniform(-.07, .07, len(g))
            ax.scatter(x[g['ok']], g['loss'][g['ok']], s=16, c=c)
            ax.scatter(x[~g['ok']], g['loss'][~g['ok']], s=16, facecolors='none', edgecolors=c)
            ax.plot([i + dx - .12, i + dx + .12], [g['loss'].median()] * 2, c='k', lw=1.5)
    ax.scatter([], [], c='C1', s=16, label='recorded consecutively')
    ax.scatter([], [], c='C0', s=16, label='random set')
    ax.scatter([], [], facecolors='none', edgecolors='grey', s=16, label='solver check failed')
    ax.set(xticks=range(len(MODELS)), yscale='log', ylabel='final loss')
    ax.set_xticklabels(MODELS, rotation=25)
    ax.legend(fontsize=8)
    fig.savefig(OUT / 'subsets.pdf')
    plt.close(fig)


def memdiode_params():
    """Violin (all 17 sets) with a swarm of the individual fits on top, per parameter, as the position inside
    the search range (log scale for scale parameters)."""
    p = pd.read_csv(RES / 'avg_subsets' / 'params_all.csv')
    p = p[p['model'] == 'Memdiode'].copy()
    p['x'] = [(np.log(a) - np.log(l)) / (np.log(h) - np.log(l)) if lg else (a - l) / (h - l)
              for a, l, h, lg in zip(p['value'], p['lo'], p['hi'], p['log'])]
    p['set'] = np.where(p['subset'].str.startswith('time'), 'recorded consecutively', 'random set')
    labels = {'Cf': r'$C_f$', 'Rfs': r'$R_{fs}$', 'Cs': r'$C_s$', 'Rsa': r'$R_{sa}$', 'R_s': r'$R_s$',
              'G_p': r'$G_p$', 'I_on': r'$I_{on}$', 'I_off': r'$I_{off}$', 'V_S': r'$V_S$', 'V_R': r'$V_R$',
              'τ_S0': r'$\tau_{S0}$', 'τ_R0': r'$\tau_{R0}$', 'η_S': r'$\eta_S$', 'η_R': r'$\eta_R$',
              'τ_rel0': r'$\tau_{rel}$', 'λ_eq': r'$\lambda_{eq}$', 'Ea_ion': r'$E_{a,ion}$', 'Ea_I': r'$E_{a,I}$',
              'α': r'$\alpha$', 'γ': r'$\gamma$'}
    p['par'] = p['name'].map(labels)
    order = [labels[n] for n in dict.fromkeys(p['name'])]
    fig, ax = plt.subplots(figsize=(11, 3.8), layout='constrained')
    sns.violinplot(data=p, x='par', y='x', order=order, cut=0, inner=None, density_norm='width', width=.8,
                   color='0.88', linewidth=.6, ax=ax)
    sns.swarmplot(data=p, x='par', y='x', order=order, hue='set', palette={'recorded consecutively': 'C1',
                  'random set': 'C0'}, size=3.2, ax=ax)
    ax.set(xlabel='', ylim=(-.03, 1.03), ylabel='position in search range')
    h = [matplotlib.lines.Line2D([], [], ls='', marker='o', ms=4, c=c, label=l)
         for c, l in (('C1', 'recorded consecutively'), ('C0', 'random set'))]
    ax.legend(handles=h, fontsize=8, loc='lower right', bbox_to_anchor=(1, 1), ncol=2, frameon=False)
    fig.savefig(OUT / 'memdiode_params.pdf')
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    fit_examples()
    errors()
    long_run()
    subsets()
    memdiode_params()
    print('figures in', OUT)
