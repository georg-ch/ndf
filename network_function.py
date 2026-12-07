import numpy as np
import pickle


def I_needed(g_L, V_reset, V_rest, V_T, tau_m, g0, g1, gr, gs, theta):
    """Calculate the input current needed to generate a given rate for a LIF-neuron with given parameters"""
    return g_L * (
        (
            V_reset
            - V_rest
            + (V_rest - V_T) * np.exp(1 / (tau_m * g(theta, g0, g1, gr, gs)))
        )
        / (1 - np.exp(1 / (tau_m * g(theta, g0, g1, gr, gs))))
    )


def g(theta, g0, g1, gr, gs):
    """Calculate a parametrized bump of firing rates"""
    return g0 + g1 * np.exp(-((np.abs(theta) / gs) ** gr))


def com(r):
    """Calculate the center of mass of a vector or a time series of center of mass of a matrix with
    dimensions (time, space)"""
    N = r.shape[1]

    angles = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    weights = r / np.sum(r, axis=1)[:, None]
    r_cos = np.cos(angles)
    r_sin = np.sin(angles)

    m_cos = np.sum(weights * r_cos, axis=1)
    m_sin = np.sum(weights * r_sin, axis=1)

    m = np.arctan2(m_sin, m_cos)
    return m


def bump_loc(rates):
    """Calculate the unwrapped location of the bump of firing rates (i.e. without the discontinuities around 0/2pi)"""
    bump_rts = com(rates)
    bump_wrapped = np.zeros(rates.shape[0])

    bump_wrapped[0] = bump_rts[0]
    round_count = 0
    for i in range(rates.shape[0] - 1):
        loc_0 = bump_rts[i]
        loc_1 = bump_rts[i + 1]
        if np.abs(loc_0 - loc_1) > np.pi:
            if loc_0 > 0:
                round_count += 2 * np.pi
            elif loc_0 < 0:
                round_count -= 2 * np.pi

        bump_wrapped[i + 1] = loc_1 + round_count
    return bump_wrapped


def save_state_double(
    sv_file, r_l0, r_r0, s_l0, s_r0, s_sl0, s_sr0, s_fl0, s_fr0, vl0, vr0
):
    """
    Save the state of the simulation to a file
    :param sv_file: string, name of the file to save to
    :param r0: float, internal rate variable state
    :param s_s0: float, internal slow synaptic variable state
    :param s_f0: float, internal fast synaptic variable state
    :param s_g0: float, internal global synaptic variable state
    :return: None
    """
    if sv_file == None:
        sv_file = input("please specify file to save state to: ") + ".p"
    pickle.dump(
        (r_l0, r_r0, s_l0, s_r0, s_sl0, s_sr0, s_fl0, s_fr0, vl0, vr0),
        open(sv_file, "wb"),
    )


def save_state(sv_file, r0, s_s0, s_f0, s_g0):
    """
    Save the state of the simulation to a file
    :param sv_file: string, name of the file to save to
    :param r0: float, internal rate variable state
    :param s_s0: float, internal slow synaptic variable state
    :param s_f0: float, internal fast synaptic variable state
    :param s_g0: float, internal global synaptic variable state
    :return: None
    """
    if sv_file == None:
        sv_file = input("please specify file to save state to: ") + ".p"
    pickle.dump((r0, s_s0, s_f0, s_g0), open(sv_file, "wb"))


def save_state_general(sv_file, *args):
    """
    Save the state of the simulation to a file
    :param sv_file: string, name of the file to save to
    :param args: tuple, all the arguments to save
    :return: None
    """
    if sv_file == None:
        sv_file = input("please specify file to save state to: ") + ".p"
    pickle.dump(args, open(sv_file, "wb"))


def save_state_single(sv_file, r0, s0, s_s0, s_f0, v0):
    """
    Save the state of the simulation to a file
    :param sv_file: string, name of the file to save to
    :param r0: float, internal rate variable state
    :param s_s0: float, internal slow synaptic variable state
    :param s_f0: float, internal fast synaptic variable state
    :param s_g0: float, internal global synaptic variable state
    :return: None
    """
    if sv_file == None:
        sv_file = input("please specify file to save state to: ") + ".p"
    pickle.dump((r0, s0, s_s0, s_f0, v0), open(sv_file, "wb"))


def load_state(ld_file):
    """
    Load the state of the simulation from a file
    :param ld_file: string, name of the file to load from
    :return: None
    """
    if ld_file == None:
        ld_file = input("please specify file to load state from: ") + ".p"
    return pickle.load(open(ld_file, "rb"))


def saveload_evaluator(string):
    """Evaluate inut string to determine which actions from (save, load) are to be taken"""
    arglist = string.split("|")
    if "save" in arglist:
        r1 = True
    else:
        r1 = False

    if "load" in arglist:
        r2 = True
    else:
        r2 = False

    return r1, r2


def RI_LIF(tau_m, V_rest, V_reset, V_T, g_L, I):
    """
    Calculate the firing rate of a LIF neuron with given parameters and input current
    :param tau_m: float, membrane time constant
    :param V_rest: float, resting potential
    :param V_reset: float, reset potential
    :param V_T: float, threshold potential
    :param g_L: float, leak conductance
    :param I: float, input current
    :return: float, firing rate
    """
    t_isi = tau_m * np.log((I / g_L + V_rest - V_reset) / (I / g_L + V_rest - V_T))
    r_isi = 1 / t_isi
    r_isi[np.isnan(r_isi)] = 0
    return r_isi


def RI_approx(tau_m, V_rest, V_reset, V_T, g_L, I):
    """
    Calculate the firing rate of a LIF neuron with given parameters and input current, approximated ReLu version
    :param tau_m: float, membrane time constant
    :param V_rest: float, resting potential
    :param V_reset: float, reset potential
    :param V_T: float, threshold potential
    :param g_L: float, leak conductance
    :param I: float, input current
    :return: float, firing rate
    """
    ret = (V_rest - V_T + I / g_L) / (tau_m * (V_T - V_reset))
    ret[ret < 0] = 0
    return ret


def td_rate_net(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
    corr=True,
):
    """
    Simulate a network of N firing rate neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :param corr: bool, whether instance of noise is the same for different outgoing synapses of the same neuron
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    sq_dt = np.sqrt(dt)

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        noise_s = np.random.normal(0, 1, size=N)
        if corr:
            noise_f = noise_s
        else:
            noise_f = np.random.normal(0, 1, size=N)

        s_s[k + 1] = (
            s_s[k]
            + (1 / tau_s) * (-s_s[k] + r[k]) * dt
            + noise_s * np.sqrt(r[k]) * sq_dt * (1 / tau_s)
        )
        s_f[k + 1] = (
            s_f[k]
            + (1 / tau_f) * (-s_f[k] + r[k]) * dt
            + noise_f * np.sqrt(r[k]) * sq_dt * (1 / tau_f)
        )
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k] + r[k]) * dt

        r[k + 1] = f(
            tau_m,
            V_rest,
            V_reset,
            V_T,
            g_L,
            W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext + I_extra * (t < t_push),
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def td_rate_net_integrate(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
    corr=True,
):
    """
    Simulate a network of N firing rate neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, firing rate integration time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :param corr: bool, whether instance of noise is the same for different outgoing synapses of the same neuron
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    sq_dt = np.sqrt(dt)

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        noise_s = np.random.normal(0, 1, size=N)
        if corr:
            noise_f = noise_s
        else:
            noise_f = np.random.normal(0, 1, size=N)

        s_s[k + 1] = (
            s_s[k]
            + (1 / tau_s) * (-s_s[k] + r[k]) * dt
            + noise_s * np.sqrt(r[k]) * sq_dt * (1 / tau_s)
        )
        s_f[k + 1] = (
            s_f[k]
            + (1 / tau_f) * (-s_f[k] + r[k]) * dt
            + noise_f * np.sqrt(r[k]) * sq_dt * (1 / tau_f)
        )
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k] + r[k]) * dt

        r[k + 1] = (
            r[k]
            + (1 / tau_r)
            * (
                -r[k]
                + f(
                    tau_m,
                    V_rest,
                    V_reset,
                    V_T,
                    g_L,
                    W_s @ s_s[k]
                    + W_f @ s_f[k]
                    + W_g @ s_g[k]
                    + I_ext
                    + I_extra * (t < t_push),
                )
            )
            * dt
        )
        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def td_rate_net_integrate_alt(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
    corr=True,
):
    """
    Simulate a network of N firing rate neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, firing rate integration time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :param corr: bool, whether instance of noise is the same for different outgoing synapses of the same neuron
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    sq_dt = np.sqrt(dt)

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        noise_s = np.random.normal(0, 1, size=N)
        noise_s = 0

        s_s[k + 1] = (
            s_s[k]
            + (1 / tau_s) * (-s_s[k] + r[k]) * dt
            + noise_s * np.sqrt(r[k]) * sq_dt * (1 / tau_s)
        )
        s_f[k + 1] = (
            s_f[k]
            + (1 / tau_f) * (-s_f[k] + r[k]) * dt
            + noise_s * np.sqrt(r[k]) * sq_dt * (1 / tau_f)
        )
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k] + r[k]) * dt

        r[k + 1] = (
            r[k]
            + (1 / tau_r)
            * (
                -r[k]
                + f(
                    tau_m,
                    V_rest,
                    V_reset,
                    V_T,
                    g_L,
                    W_s @ s_s[k]
                    + W_f @ s_f[k]
                    + W_g @ s_g[k]
                    + I_ext
                    + I_extra * (t < t_push),
                )
            )
            * dt
        )
        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r, s_s


def td_rate_net_integrate_push(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    push_loc,
    stim_mode,
    sv_file,
    saveload,
    f=RI_approx,
    corr=True,
):
    """
    Simulate a network of N firing rate neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, firing rate integration time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :param corr: bool, whether instance of noise is the same for different outgoing synapses of the same neuron
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    sq_dt = np.sqrt(dt)

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    if stim_mode == "cos":
        I_extra = (np.cos(theta - push_loc) + 1) * I_push
        I_extraf = np.zeros(N)
        I_extrar = np.zeros(N)
    elif stim_mode == "rand":
        I_extra = np.random.uniform(size=N) * I_push
        I_extra = (np.cos(3 * theta - push_loc) + 1) * I_push
        I_extra = np.zeros(N)
        I_extraf = np.zeros(N)
        for i in range(N):
            if int(i / 10) & 0x1:
                I_extra[i] = I_push
                I_extraf[i] = 0
            else:
                I_extra[i] = 0
                I_extraf[i] = I_push
        I_extrar = np.zeros(N)
    elif stim_mode == "rate":
        I_extra = np.zeros(N)
        I_extraf = np.zeros(N)
        I_extrar = (np.cos(theta * 5 - push_loc) + 1) * I_push

    for k, t in enumerate(times[:-1]):
        noise_s = np.random.normal(0, 1, size=N)

        s_s[k + 1] = (
            s_s[k] + (1 / tau_s) * (-s_s[k] + r[k] + I_extra * (t < t_push)) * dt
        )  # + noise_s * np.sqrt(r[k]) * sq_dt * (1 / tau_s)
        s_f[k + 1] = (
            s_f[k] + (1 / tau_f) * (-s_f[k] + r[k] + I_extra * (t < t_push)) * dt
        )  # + noise_f * np.sqrt(r[k]) * sq_dt * (1 / tau_f)
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k] + r[k]) * dt

        r[k + 1] = (
            r[k]
            + (1 / tau_r)
            * (
                -r[k]
                + f(
                    tau_m,
                    V_rest,
                    V_reset,
                    V_T,
                    g_L,
                    W_s @ s_s[k]
                    + W_f @ s_f[k]
                    + W_g @ s_g[k]
                    + I_ext
                    + I_extrar * (t < t_push),
                )
            )
            * dt
        )
        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r, s_s, s_f, s_g


def poisson_net(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k]) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        r[k + 1] = f(
            tau_m,
            V_rest,
            V_reset,
            V_T,
            g_L,
            W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext + I_extra * (t < t_push),
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def poisson_anti_net(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k]) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        r[k + 1] = f(
            tau_m,
            V_rest,
            V_reset,
            V_T,
            g_L,
            W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext + I_extra * (t < t_push),
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, W_s, W_f, W_g, r


def poisson_net_integrate(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current. firing rates integrate synaptic
    currents with constant tau_r
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, time constant for firing rate integration
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    # customize! local excitation, local inhibition
    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k]) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        r[k + 1] = r[k] + (1 / tau_r) * dt * (
            -r[k]
            + f(
                tau_m,
                V_rest,
                V_reset,
                V_T,
                g_L,
                W_s @ s_s[k]
                + W_f @ s_f[k]
                + W_g @ s_g[k]
                + I_ext
                + I_extra * (t < t_push),
            )
        )

        # r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def poisson_net_integrate_ret(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current. firing rates integrate synaptic
    currents with constant tau_r
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, time constant for firing rate integration
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    # customize! local excitation, local inhibition
    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k]) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        r[k + 1] = r[k] + (1 / tau_r) * dt * (
            -r[k]
            + f(
                tau_m,
                V_rest,
                V_reset,
                V_T,
                g_L,
                W_s @ s_s[k]
                + W_f @ s_f[k]
                + W_g @ s_g[k]
                + I_ext
                + I_extra * (t < t_push),
            )
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r, s_s, s_f, s_g


def poisson_net(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k]) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        r[k + 1] = f(
            tau_m,
            V_rest,
            V_reset,
            V_T,
            g_L,
            W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext + I_extra * (t < t_push),
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def poisson_net_integrate(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current. firing rates integrate synaptic
    currents with constant tau_r
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, time constant for firing rate integration
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    # customize! local excitation, local inhibition
    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k]) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        r[k + 1] = r[k] + (1 / tau_r) * dt * (
            -r[k]
            + f(
                tau_m,
                V_rest,
                V_reset,
                V_T,
                g_L,
                W_s @ s_s[k]
                + W_f @ s_f[k]
                + W_g @ s_g[k]
                + I_ext
                + I_extra * (t < t_push),
            )
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def poisson_net_perturb(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
    stim_angle=0,
    stim_mode="cos",
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current. firing rates integrate synaptic
    currents with constant tau_r
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, time constant for firing rate integration
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    # customize! local excitation, local inhibition
    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    if stim_mode == "cos":
        I_extra = (np.cos(theta - stim_angle) + 1) * I_push
    else:
        I_extra = np.zeros(N)
        I_extra[int(N * (stim_angle - np.pi) / (2 * np.pi))] = I_push
    for k, t in enumerate(times[:-1]):
        s_s[k + 1] = s_s[k] + (1 / tau_s) * (-s_s[k] + I_extra * (t < t_push)) * dt
        s_f[k + 1] = s_f[k] + (1 / tau_f) * (-s_f[k]) * dt
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k]) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s[k + 1] += spiking * (1 / tau_s)
        s_f[k + 1] += spiking * (1 / tau_f)
        s_g[k + 1] += spiking * (1 / tau_g)

        # r[k + 1] = r[k] + (1 / tau_r) * dt * (-r[k] + f(tau_m, V_rest, V_reset, V_T, g_L,
        #                                                W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext + I_extra * (
        #                                                        t < t_push)))
        r[k + 1] = r[k] + (1 / tau_r) * dt * (
            -r[k]
            + f(
                tau_m,
                V_rest,
                V_reset,
                V_T,
                g_L,
                W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext,
            )
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r, s_s


def com_single(r):
    """Calculate the center of mass of a vector or a time series of center of mass of a matrix with
    dimensions (time, space)"""
    N = r.shape[0]

    angles = np.linspace(-np.pi, np.pi - np.pi / N, N)
    weights = r / np.sum(r)
    r_cos = np.cos(angles)
    r_sin = np.sin(angles)

    m_cos = np.sum(weights * r_cos)
    m_sin = np.sum(weights * r_sin)

    m = np.arctan2(m_sin, m_cos)
    return m


def phi(tau_m, V_rest, V_reset, V_T, g_L, I):
    a = 1 / (g_L * tau_m * (V_T - V_reset))
    b = g_L * (V_T - V_rest)
    ret = a * (I - b)
    ret[ret < 0] = 0
    return ret


def phi_prime(tau_m, V_rest, V_reset, V_T, g_L, I):
    a = 1 / (g_L * tau_m * (V_T - V_reset))
    b = g_L * (V_T - V_rest)
    return a * (I > b)


def analytical_D(r, dg_s, dg_f, phi_pr, tau_s, tau_f):
    num = (dg_s**2 + 2 * dg_s * dg_f + dg_f**2) @ r
    denom = (
        (tau_s * dg_s**2 + (tau_s + tau_f) * dg_s * dg_f + tau_f * dg_f**2) @ phi_pr
    ) ** 2
    return 0.5 * num / denom


def td_rate_net_pert(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    S0,
    S1,
    Sd,
    sv_file,
    saveload,
    f=RI_approx,
    corr=True,
):
    """
    Simulate a network of N firing rate neurons with given parameters and input current
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :param corr: bool, whether instance of noise is the same for different outgoing synapses of the same neuron
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros((times.shape[0], N))
    s_f = np.zeros((times.shape[0], N))
    s_g = np.zeros((times.shape[0], N))

    sq_dt = np.sqrt(dt)

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s[0, :] = s_s0
        s_f[0, :] = s_f0
        s_g[0, :] = s_g0

    I_extra = np.zeros((times.shape[0], N))
    I_extra[(times < Sd)] = S0 + S1 * np.cos(theta)
    for k, t in enumerate(times[:-1]):
        noise_s = np.random.normal(0, 1, size=N)
        if corr:
            noise_f = noise_s
        else:
            noise_f = np.random.normal(0, 1, size=N)

        s_s[k + 1] = (
            s_s[k] + (1 / tau_s) * (-s_s[k] + r[k]) * dt
        )  # + noise_s * np.sqrt(r[k]) * sq_dt * (1 / tau_s)
        s_f[k + 1] = (
            s_f[k] + (1 / tau_f) * (-s_f[k] + r[k]) * dt
        )  # + noise_f * np.sqrt(r[k]) * sq_dt * (1 / tau_f)
        s_g[k + 1] = s_g[k] + (1 / tau_g) * (-s_g[k] + r[k]) * dt

        r[k + 1] = f(
            tau_m,
            V_rest,
            V_reset,
            V_T,
            g_L,
            W_s @ s_s[k] + W_f @ s_f[k] + W_g @ s_g[k] + I_ext + I_extra[k],
        )

        r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s[-1], s_f[-1], s_g[-1])

    return times, r


def poisson_net_fast(
    N,
    t_end,
    dt,
    alpha_s,
    alpha_f,
    alpha_g,
    tau_s,
    tau_f,
    tau_g,
    tau_r,
    tau_m,
    V_rest,
    V_reset,
    V_T,
    g_L,
    I_ext,
    I_push,
    t_push,
    sv_file,
    saveload,
    f=RI_approx,
):
    """
    Simulate a network of N Poisson-neurons with given parameters and input current. firing rates integrate synaptic
    currents with constant tau_r
    :param N: int, number of neurons
    :param t_end: float, end time of simulation
    :param dt: float, time step
    :param alpha_s: float, slow synaptic connection strength
    :param alpha_f: float, fast synaptic connection strength
    :param alpha_g: float, global synaptic connection strength
    :param tau_s: float, slow synaptic time constant
    :param tau_f: float, fast synaptic time constant
    :param tau_g: float, global synaptic time constant
    :param tau_r: float, time constant for firing rate integration
    :param tau_m: float, membrane time constant (nonlinearity parameter)
    :param V_rest: float, resting potential (nonlinearity parameter)
    :param V_reset: float, reset potential (nonlinearity parameter)
    :param V_T: float, threshold potential (nonlinearity parameter)
    :param g_L: float, leak conductance (nonlinearity parameter)
    :param I_ext: float, external input current
    :param I_push: float, push strength during t_push if saveload==True
    :param t_push: float, push duration if saveload==True
    :param sv_file: string, name of file to save/load state to/from is saveload==True
    :param saveload: string, 'save', 'load' or 'save|load' to save/load state to/from file
    :param f: function, nonlinear transfer function
    :return: times[int(t_end/dt)], rates[int(t_end/dt), N]
    """
    sv, ld = saveload_evaluator(saveload)
    ld_file = sv_file

    times = np.arange(0, t_end, dt)
    r = np.zeros((times.shape[0], N))
    s_s = np.zeros(N)  # np.zeros((times.shape[0], N))
    s_f = np.zeros(N)  # np.zeros((times.shape[0], N))
    s_g = np.zeros(N)  # np.zeros((times.shape[0], N))

    theta = np.linspace(-np.pi, np.pi - 2 * np.pi / N, N)
    R = np.cos((theta.reshape((N, 1)) - theta.reshape((N, 1)).T))
    J = np.ones((N, N))

    # customize! local excitation, local inhibition
    W_s = alpha_s * (R + 1) / 2
    W_f = alpha_f * (-R - 1) / 2
    W_g = -alpha_g * J

    if ld:
        r0, s_s0, s_f0, s_g0 = load_state(ld_file)
        r[0, :] = r0
        s_s = s_s0
        s_f = s_f0
        s_g = s_g0

    I_extra = (saveload == "save") * (np.cos(theta) + 1) * I_push
    for k, t in enumerate(times[:-1]):
        s_s += (1 / tau_s) * (-s_s) * dt
        s_f += (1 / tau_f) * (-s_f) * dt
        s_g += (1 / tau_g) * (-s_g) * dt

        spiking_probs = r[k] * dt
        spiking = np.random.uniform(0, 1, size=N) < spiking_probs
        s_s += spiking * (1 / tau_s)
        s_f += spiking * (1 / tau_f)
        s_g += spiking * (1 / tau_g)

        r[k + 1] = r[k] + (1 / tau_r) * dt * (
            -r[k]
            + f(
                tau_m,
                V_rest,
                V_reset,
                V_T,
                g_L,
                W_s @ s_s + W_f @ s_f + W_g @ s_g + I_ext + I_extra * (t < t_push),
            )
        )

        # r[r < 0] = 0

    if sv:
        save_state(sv_file, r[-1], s_s, s_f, s_g)

    return times, r


# %%
