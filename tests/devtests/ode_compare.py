"""
Compare the TB model (tbsim.TB) as an ODE and as agents on a contact network

The same declared model runs three ways:

- as agents, on a random network of `K_CONTACTS` fresh contacts each per step, at `beta/K_CONTACTS` per contact;
- as an ODE on the same network: the same model under another solver, so it agrees with the agents' mean to within
  their noise (late in the run, as TB declines, some runs of agents die out, which pulls their mean below it);
- as an ODE with homogeneous mixing, at `beta` contacts per person per year (mass action).

The network ODE and the agents fall below mass action. In a step of length dt, a contact transmits at most once, with
probability 1 - exp(-b*dt) rather than b*dt, so the effective `beta` is lower by a share of about `beta`*dt/(2*K). This
gap is per-step saturation, not contacts running out, since the contacts are fresh each step. With `beta` = 9 and
`K_CONTACTS` = 10 at monthly steps, that is about 4% less transmission. The default rates sit just above threshold, so
the result is about 40% less prevalence. The gap vanishes as `K_CONTACTS` grows (mass action is the limit), and widens
on a sparse network. To carry a mass-action `beta` over to a network instead, use b = -ln(1 - `beta`*dt/K)/dt per
contact.

Births replace every death in all three (the model's `mu`), so the population stays the same size.

Run with::

    python ode_compare.py
"""
import numpy as np
import sciris as sc
import starsim as ss
import matplotlib.pyplot as plt
import tbsim

START, STOP = 1950, 2100
K_CONTACTS = 10 # The number of contacts each agent has
N_AGENTS = 10_000
N_RUNS = 10 # The number of runs as agents
init = dict(symptomatic=0.01) # As the reference ODE (lshtm_ode.R)
groups = dict(
    susceptible = ['susceptible'],
    latent      = ['infection'],
    cleared     = ['cleared', 'recovered', 'treated'],
    active      = ['non_infectious', 'non_infectious_post', 'asymptomatic', 'symptomatic'],
    infectious  = ['asymptomatic', 'symptomatic'],
)


def make(kind):
    """ The model as 'agents', as an ODE on the same network ('network'), or as an ODE with mass action ('mass') """
    kw = dict(start=START, stop=STOP, dt=ss.months(1), total_pop=N_AGENTS, verbose=0)
    if kind == 'mass':
        return ss.Sim(tbsim.TB(init=init), solver='ode', **kw)
    beta = tbsim.tb_pars().beta.raw.value/K_CONTACTS
    net = ss.RandomNet(n_contacts=ss.constant(K_CONTACTS))
    if kind == 'network':
        return ss.Sim(tbsim.TB(beta=beta, init=init), networks=net, solver='ode', **kw)
    return ss.Sim(tbsim.TB(beta=beta, init=init), networks=net, n_agents=N_AGENTS, **kw)


def fractions(res, alive):
    """ The share of people in each group of states """
    return sc.objdict({key:sum(np.asarray(res[s]) for s in states)/alive for key,states in groups.items()})


if __name__ == '__main__':
    mass = make('mass').run()
    network = make('network').run()
    msim = ss.parallel(make('agents'), n_runs=N_RUNS)
    t = mass.t.yearvec
    odes = sc.objdict({'ODE, mass action':fractions(mass.results.tb, mass.results.alive.values),
                       'ODE, same network':fractions(network.results.tb, network.results.alive.values)})
    abm_frac = fractions(msim.results.tb, msim.results.alive.values) # One row per run

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, key in zip(axs.flat, list(groups) + ['active']):
        ax.plot(t, abm_frac[key].T, lw=1, alpha=0.2, color='C3')
        ax.plot(t, abm_frac[key].mean(axis=0), lw=2, color='C3', label=f'Agents (mean of {N_RUNS})')
        for (label, frac), style in zip(odes.items(), ['-', '--']):
            ax.plot(t, frac[key], lw=2.5, ls=style, color='k', label=label)
        ax.set_title(key.capitalize() + (' (log scale)' if ax is axs.flat[-1] else ''))
        ax.set_xlabel('Year')
        ax.set_ylabel('Share of people')
        if ax is axs.flat[-1]:
            ax.set_yscale('log')
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f'tbsim.TB as an ODE and as agents ({K_CONTACTS} contacts each), {START}–{STOP}')
    sc.figlayout()
    fig.savefig('ode_compare.png', dpi=120)

    for name, f in [(k, v.active) for k,v in odes.items()] + [('Agents (mean)', abm_frac.active.mean(axis=0))]:
        print(f'{name:18s} active TB: ' + ', '.join(f'{f[i]:.4f}' for i in [0, len(f)//2, -1]) + f' (at {START}, {(START + STOP)//2}, {STOP})')
