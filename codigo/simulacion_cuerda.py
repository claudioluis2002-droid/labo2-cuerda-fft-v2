from pathlib import Path
import csv
import json
import os
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'labo2-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded

L = 1.0
T_TENSION = 100.0
MU = 0.01
C = np.sqrt(T_TENSION / MU)
A_AMP = 0.005


def deformacion_triangular(x, a, A=A_AMP, L=L):
    y0 = np.zeros_like(x, dtype=float)
    izq = x <= a
    der = x > a
    y0[izq] = (A / a) * x[izq]
    y0[der] = (A / (L - a)) * (L - x[der])
    y0.put(0, 0.0)
    y0.put(-1, 0.0)
    return y0

def coeficientes_fourier_triangular(n_max, a, A=A_AMP, L=L):
    n = np.arange(1, n_max + 1, dtype=float)
    return (2.0 * A * L**2 / (n**2 * np.pi**2 * a * (L - a))) * np.sin(n * np.pi * a / L)

def solucion_analitica_triangular(x, t, a, n_modos=200, A=A_AMP, L=L, c=C):
    Bn = coeficientes_fourier_triangular(n_modos, a, A=A, L=L)
    n = np.arange(1, n_modos + 1, dtype=float)
    omega_n = n * np.pi * c / L
    senos = np.sin(np.outer(n * np.pi / L, x))
    cosenos = np.cos(np.outer(t, omega_n))
    return (cosenos * Bn) @ senos


def energia_inicial_analitica(a, A=A_AMP, L=L, T=T_TENSION):
    return (T * A**2 * L) / (2.0 * a * (L - a))


def calcular_energias_discretas(y_curr, y_prev, dx, dt, mu=MU, T=T_TENSION):
    """
    [CORRECCIÓN PUNTO 2 - Revisión del cálculo e invariante de energía]
    Se separa la energía aproximada (con producto cruzado s^{n+1}*s^n, que oscila
    periódicamente con O(dt^2)) del invariante discreto exacto del esquema implícito
    con pesos (1/4, 1/2, 1/4), cuya energía potencial usa el promedio ((s^{n+1}+s^n)/2)^2.
    """
    v = (y_curr[1:-1] - y_prev[1:-1]) / dt
    e_cin = 0.5 * mu * dx * np.sum(v**2)
    s_curr = (y_curr[1:] - y_curr[:-1]) / dx
    s_prev = (y_prev[1:] - y_prev[:-1]) / dx
    e_pot_aprox = 0.5 * T * dx * np.sum(s_curr * s_prev)
    s_prom = 0.5 * (s_curr + s_prev)
    e_pot_inv = 0.5 * T * dx * np.sum(s_prom**2)
    return (
        float(e_cin),
        float(e_pot_aprox),
        float(e_cin + e_pot_aprox),
        float(e_pot_inv),
        float(e_cin + e_pot_inv),
    )


def resolver_cuerda_implicita(y0, Nx, dt, n_pasos, L=L, c=C, mu=MU, T=T_TENSION,
                              guardar_todo=False, indices_sensores=None):
    dx = L / Nx
    sigma = c * dt / dx
    alpha = 0.25 * sigma**2
    n_int = Nx - 1

    ab = np.zeros((3, n_int))
    ab[0, 1:] = -alpha
    ab[1, :] = 1.0 + 2.0 * alpha
    ab[2, :-1] = -alpha

    y_prev = y0.copy()
    y_prev.put(0, 0.0)
    y_prev.put(-1, 0.0)

    y_curr = np.zeros_like(y_prev)
    d2_y0 = y_prev[2:] - 2.0 * y_prev[1:-1] + y_prev[:-2]
    rhs0 = y_prev[1:-1] + 0.25 * (sigma**2) * d2_y0
    y_curr[1:-1] = solve_banded((1, 1), ab, rhs0)

    t_vec = np.arange(n_pasos + 1) * dt
    e_cin = np.zeros(n_pasos)
    e_pot_aprox = np.zeros(n_pasos)
    e_tot_aprox = np.zeros(n_pasos)
    e_pot_inv = np.zeros(n_pasos)
    e_tot_inv = np.zeros(n_pasos)

    ec0, ep_a0, et_a0, ep_i0, et_i0 = calcular_energias_discretas(y_curr, y_prev, dx, dt, mu=mu, T=T)
    e_cin.put(0, ec0)
    e_pot_aprox.put(0, ep_a0)
    e_tot_aprox.put(0, et_a0)
    e_pot_inv.put(0, ep_i0)
    e_tot_inv.put(0, et_i0)

    historial = np.zeros((n_pasos + 1, Nx + 1)) if guardar_todo else None
    if guardar_todo:
        historial[0, :] = y_prev
        historial[1, :] = y_curr

    sensores = np.zeros((n_pasos + 1, len(indices_sensores))) if indices_sensores else None
    if indices_sensores:
        sensores[0, :] = y_prev[indices_sensores]
        sensores[1, :] = y_curr[indices_sensores]

    for n in range(1, n_pasos):
        d2_curr = y_curr[2:] - 2.0 * y_curr[1:-1] + y_curr[:-2]
        d2_prev = y_prev[2:] - 2.0 * y_prev[1:-1] + y_prev[:-2]
        rhs = 2.0 * y_curr[1:-1] - y_prev[1:-1] + alpha * (2.0 * d2_curr + d2_prev)
        y_next = np.zeros_like(y_curr)
        y_next[1:-1] = solve_banded((1, 1), ab, rhs)

        vals_e = calcular_energias_discretas(y_next, y_curr, dx, dt, mu=mu, T=T)
        e_cin[n], e_pot_aprox[n], e_tot_aprox[n], e_pot_inv[n], e_tot_inv[n] = vals_e

        if guardar_todo:
            historial[n + 1, :] = y_next
        if indices_sensores:
            sensores[n + 1, :] = y_next[indices_sensores]
        y_prev = y_curr
        y_curr = y_next

    return {
        't': t_vec,
        'y_final': y_curr,
        'e_cin': e_cin,
        'e_pot_aprox': e_pot_aprox,
        'energia': e_tot_aprox,
        'e_pot_inv': e_pot_inv,
        'energia_invariante': e_tot_inv,
        'historial': historial,
        'sensores': sensores,
        'sigma': sigma,
    }

def extraer_amplitud_y_fase_modo1(t_vec, y_centro, omega1):
    M_ls = np.column_stack((np.cos(omega1 * t_vec), np.sin(omega1 * t_vec)))
    coef, _, _, _ = np.linalg.lstsq(M_ls, y_centro, rcond=None)
    c0, c1 = float(coef.item(0)), float(coef.item(1))
    amp_num = float(np.hypot(c0, c1))
    fase_atraso = float(np.arctan2(c1, c0))
    err_amp_rel = abs(amp_num - A_AMP) / A_AMP
    return amp_num, err_amp_rel, abs(fase_atraso)

def verificar_modo_unico(salida, figuras):
    """
    [CORRECCIÓN PUNTO 3 - Verificación ampliada en todo el intervalo y refinamiento separado]
    1. Se evalúa el error L2 espacio-temporal y el desfase acumulado en TODO el intervalo
       [0, 10*T1] (y no solo en el instante final t = 0.20 s).
    2. Se realizan dos barridos independientes: primero refinando dt (con Nx=800 fijo)
       y luego refinando dx (con dt=10 us fijo), confirmando orden O(dt^2, dx^2) en
       amplitud y tiempo de oscilación sin concluir erróneamente cuarto orden.
    """
    t_total = 0.20
    omega1 = np.pi * C / L
    Nx_base = 200
    dt_base = 1.0e-4
    n_pasos_base = int(round(t_total / dt_base))
    x_base = np.linspace(0, L, Nx_base + 1)
    y0_base = A_AMP * np.sin(np.pi * x_base / L)

    res_base = resolver_cuerda_implicita(y0_base, Nx_base, dt_base, n_pasos_base, guardar_todo=True)
    t_vec = res_base['t']
    y_num_centro = res_base['historial'][:, Nx_base // 2]
    y_exa_centro = A_AMP * np.cos(omega1 * t_vec)

    Y_exa_todo = A_AMP * np.outer(np.cos(omega1 * t_vec), np.sin(np.pi * x_base / L))
    dx_base = L / Nx_base
    err_l2_global_base = float(np.sqrt(np.mean(dx_base * np.sum((res_base['historial'] - Y_exa_todo)**2, axis=1))))
    err_max_global_base = float(np.max(np.abs(res_base['historial'] - Y_exa_todo)))
    _, err_amp_rel, err_fase_rad = extraer_amplitud_y_fase_modo1(t_vec, y_num_centro, omega1)

    # Barrido 1: Refinamiento temporal con Nx = 800 fijo
    Nx_fijo = 800
    dx_fijo = L / Nx_fijo
    x_fijo = np.linspace(0, L, Nx_fijo + 1)
    y0_fijo = A_AMP * np.sin(np.pi * x_fijo / L)
    refinamiento_dt = []
    for dt in (2.0e-4, 1.0e-4, 5.0e-5, 2.5e-5):
        n_pasos = int(round(t_total / dt))
        sim = resolver_cuerda_implicita(y0_fijo, Nx_fijo, dt, n_pasos, guardar_todo=True)
        Y_ex = A_AMP * np.outer(np.cos(omega1 * sim['t']), np.sin(np.pi * x_fijo / L))
        err_l2 = float(np.sqrt(np.mean(dx_fijo * np.sum((sim['historial'] - Y_ex)**2, axis=1))))
        err_max = float(np.max(np.abs(sim['historial'] - Y_ex)))
        _, e_amp, e_fase = extraer_amplitud_y_fase_modo1(sim['t'], sim['historial'][:, Nx_fijo // 2], omega1)
        refinamiento_dt.append((Nx_fijo, dx_fijo, dt, sim['sigma'], err_l2, err_max, e_amp, e_fase))

    # Barrido 2: Refinamiento espacial con dt = 10 us fijo
    dt_fijo = 1.0e-5
    n_pasos_fijo = int(round(t_total / dt_fijo))
    refinamiento_dx = []
    for Nx in (50, 100, 200, 400, 800):
        dx = L / Nx
        x = np.linspace(0, L, Nx + 1)
        y0 = A_AMP * np.sin(np.pi * x / L)
        sim = resolver_cuerda_implicita(y0, Nx, dt_fijo, n_pasos_fijo, guardar_todo=True)
        Y_ex = A_AMP * np.outer(np.cos(omega1 * sim['t']), np.sin(np.pi * x / L))
        err_l2 = float(np.sqrt(np.mean(dx * np.sum((sim['historial'] - Y_ex)**2, axis=1))))
        err_max = float(np.max(np.abs(sim['historial'] - Y_ex)))
        _, e_amp, e_fase = extraer_amplitud_y_fase_modo1(sim['t'], sim['historial'][:, Nx // 2], omega1)
        refinamiento_dx.append((Nx, dx, dt_fijo, sim['sigma'], err_l2, err_max, e_amp, e_fase))
    guardar_csv(
        salida / 'verificacion_refinamiento_dt.csv',
        ('Nx', 'dx_m', 'dt_s', 'sigma', 'error_L2_global_m', 'error_max_global_m', 'error_amp_rel', 'error_fase_rad'),
        refinamiento_dt,
    )
    guardar_csv(
        salida / 'verificacion_refinamiento_dx.csv',
        ('Nx', 'dx_m', 'dt_s', 'sigma', 'error_L2_global_m', 'error_max_global_m', 'error_amp_rel', 'error_fase_rad'),
        refinamiento_dx,
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8))
    ax0, ax1, ax2, ax3 = axes.flat

    ax0.plot(t_vec * 1000, y_exa_centro * 1000, 'k-', lw=1.3, label='Analítica exacta')
    ax0.plot(t_vec * 1000, y_num_centro * 1000, '--', color='#174c70', lw=1.2,
             label=f'Implícito ($N_x=200$, $\\sigma={res_base["sigma"]:.1f}$)')
    ax0.set(xlabel='Tiempo (ms)', ylabel='Desplazamiento en $x=L/2$ (mm)',
            title='Evolución completa durante 10 oscilaciones ($0{,}20$ s)', xlim=(0, 200))
    ax0.legend(fontsize=8.2, loc='upper right')
    ax0.grid(alpha=0.25)

    residuo_centro = (y_num_centro - y_exa_centro) * 1000
    ax1.plot(t_vec * 1000, residuo_centro, color='#bb5533', lw=1.2)
    ax1.axhline(0, color='0.5', lw=0.7)
    ax1.set(xlabel='Tiempo (ms)', ylabel='Error $y_{\\mathrm{num}} - y_{\\mathrm{ex}}$ (mm)',
            title='Crecimiento del desfase a lo largo del intervalo', xlim=(0, 200))
    ax1.grid(alpha=0.25)

    dts = np.array(refinamiento_dt)[:, 2]
    errs_dt = np.array(refinamiento_dt)[:, 4]
    fases_dt = np.array(refinamiento_dt)[:, 7]
    ax2.loglog(dts * 1e6, errs_dt * 1000, 'o-', color='#174c70', lw=1.5, label='Error $L_2$ global (mm)')
    ax2.loglog(dts * 1e6, fases_dt * 10, 's--', color='#2e7d32', lw=1.3, label='Error de fase $\\Delta\\phi \\times 10$ (rad)')
    ref_dt2 = errs_dt.item(0) * (dts / dts.item(0))**2
    ax2.loglog(dts * 1e6, ref_dt2 * 1000, 'k:', lw=1.2, label='Pendiente $\\mathcal{O}(\\Delta t^2)$')
    ax2.set(xlabel='Paso temporal $\\Delta t$ ($\\mu$s)', ylabel='Magnitud del error',
            title='Refinamiento temporal ($N_x = 800$ fijo)')
    ax2.legend(fontsize=8.0, loc='upper left')
    ax2.grid(True, which='both', alpha=0.25)

    dxs = np.array(refinamiento_dx)[:, 1]
    errs_dx = np.array(refinamiento_dx)[:, 4]
    fases_dx = np.array(refinamiento_dx)[:, 7]
    ax3.loglog(dxs * 1000, errs_dx * 1000, 'o-', color='#bb5533', lw=1.5, label='Error $L_2$ global (mm)')
    ax3.loglog(dxs * 1000, fases_dx * 10, 's--', color='#6a1b9a', lw=1.3, label='Error de fase $\\Delta\\phi \\times 10$ (rad)')
    ref_dx2 = errs_dx.item(0) * (dxs / dxs.item(0))**2
    ax3.loglog(dxs * 1000, ref_dx2 * 1000, 'k:', lw=1.2, label='Pendiente $\\mathcal{O}(\\Delta x^2)$')
    ax3.set(xlabel='Paso espacial $\\Delta x$ (mm)', ylabel='Magnitud del error',
            title='Refinamiento espacial ($\\Delta t = 10\\,\\mu$s fijo)')
    ax3.legend(fontsize=8.0, loc='upper left')
    ax3.grid(True, which='both', alpha=0.25)

    fig.tight_layout()
    fig.savefig(figuras / 'fig1_verificacion_modo1.pdf')
    fig.savefig(figuras / 'fig1_verificacion_modo1.png')
    plt.close(fig)

    orden_dt = float(np.polyfit(np.log(dts), np.log(errs_dt), 1).item(0))
    orden_dx = float(np.polyfit(np.log(dxs), np.log(errs_dx), 1).item(0))
    return {
        'sigma_base': res_base['sigma'],
        'error_L2_global_base_mm': err_l2_global_base * 1000,
        'error_max_global_base_mm': err_max_global_base * 1000,
        'error_amplitud_relativo': err_amp_rel,
        'error_fase_rad': err_fase_rad,
        'orden_convergencia_temporal': orden_dt,
        'orden_convergencia_espacial': orden_dx,
    }

def verificar_energia_discreta(salida, figuras):
    """
    [CORRECCIÓN PUNTO 2 - Evolución temporal de la energía y efecto de reducir dt]
    Muestra el intercambio periódico entre E_cin y E_pot durante el movimiento,
    compara la fluctuación acotada de E_tot,aprox frente al invariante exacto E_tilde,
    y verifica que al reducir dt la oscilación de E_tot,aprox disminuye como O(dt^2).
    """
    Nx = 660
    x = np.linspace(0, L, Nx + 1)
    y0_tri = deformacion_triangular(x, 0.4 * L)
    t_total = 0.06
    dt_base = 1.0e-4
    n_pasos = int(round(t_total / dt_base))

    sim = resolver_cuerda_implicita(y0_tri, Nx, dt_base, n_pasos)
    t_mid_ms = (sim['t'][:-1] + 0.5 * dt_base) * 1000.0
    e0_aprox = float(sim['energia'].item(0))
    e0_inv = float(sim['energia_invariante'].item(0))
    osc_rel_base = float(np.max(np.abs(sim['energia'] - e0_aprox)) / e0_aprox)
    deriva_inv_base = float(np.max(np.abs(sim['energia_invariante'] - e0_inv)) / e0_inv)

    guardar_csv(
        salida / 'verificacion_energia_tiempo.csv',
        ('t_mid_s', 'E_cin_J', 'E_pot_aprox_J', 'E_tot_aprox_J', 'E_tot_invariante_J'),
        zip(t_mid_ms / 1000.0, sim['e_cin'], sim['e_pot_aprox'], sim['energia'], sim['energia_invariante']),
    )

    filas_dt = []
    for dt in (2.0e-4, 1.0e-4, 5.0e-5, 2.5e-5):
        np_dt = int(round(t_total / dt))
        s_dt = resolver_cuerda_implicita(y0_tri, Nx, dt, np_dt)
        e0_a = float(s_dt['energia'].item(0))
        e0_i = float(s_dt['energia_invariante'].item(0))
        osc_a = float(np.max(np.abs(s_dt['energia'] - e0_a)) / e0_a)
        osc_i = float(np.max(np.abs(s_dt['energia_invariante'] - e0_i)) / e0_i)
        filas_dt.append((dt, s_dt['sigma'], e0_a, osc_a, e0_i, osc_i))

    guardar_csv(
        salida / 'verificacion_energia_dt.csv',
        ('dt_s', 'sigma', 'E0_aprox_J', 'osc_rel_max_aprox', 'E0_invariante_J', 'deriva_rel_max_inv'),
        filas_dt,
    )

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
    ax0, ax1, ax2 = axes.flat

    ax0.plot(t_mid_ms, sim['e_cin'] * 1000, color='#174c70', lw=1.2, label='$E_{\\mathrm{cin}}$')
    ax0.plot(t_mid_ms, sim['e_pot_aprox'] * 1000, color='#bb5533', lw=1.2, label='$E_{\\mathrm{pot,aprox}}$')
    ax0.plot(t_mid_ms, sim['energia'] * 1000, 'k-', lw=1.4, label='$E_{\\mathrm{tot,aprox}}$')
    ax0.set(xlabel='Tiempo (ms)', ylabel='Energía (mJ)', title='Intercambio cinético-potencial ($a/L=2/5$)', xlim=(0, 60))
    ax0.legend(fontsize=8.0, loc='center right')
    ax0.grid(alpha=0.25)

    ax1.plot(t_mid_ms, (sim['energia'] - e0_aprox) / e0_aprox * 1e4, color='#bb5533', lw=1.2,
             label='Aproximada $E_{\\mathrm{tot,aprox}}$')
    ax1.plot(t_mid_ms, (sim['energia_invariante'] - e0_inv) / e0_inv * 1e4, '--', color='#2e7d32', lw=1.3,
             label='Invariante exacto $\\tilde{E}$')
    ax1.set(xlabel='Tiempo (ms)', ylabel='Variación $(E - E_0)/E_0$ ($\\times 10^{-4}$)',
            title='Fluctuación temporal de la energía', xlim=(0, 60))
    ax1.legend(fontsize=8.0, loc='upper right')
    ax1.grid(alpha=0.25)

    dts_e = np.array(filas_dt)[:, 0]
    oscs_e = np.array(filas_dt)[:, 3]
    ax2.loglog(dts_e * 1e6, oscs_e, 'o-', color='#174c70', lw=1.5, label='Oscilación $\\max|\\Delta E_{\\mathrm{aprox}}|/E_0$')
    ref_e2 = oscs_e.item(0) * (dts_e / dts_e.item(0))**2
    ax2.loglog(dts_e * 1e6, ref_e2, 'k:', lw=1.2, label='Pendiente $\\mathcal{O}(\\Delta t^2)$')
    ax2.set(xlabel='Paso temporal $\\Delta t$ ($\\mu$s)', ylabel='Variación relativa máxima',
            title='Reducción de fluctuación con $\\Delta t$')
    ax2.legend(fontsize=8.0, loc='upper left')
    ax2.grid(True, which='both', alpha=0.25)

    fig.tight_layout()
    fig.savefig(figuras / 'fig2_energia_discreta.pdf')
    fig.savefig(figuras / 'fig2_energia_discreta.png')
    plt.close(fig)

    orden_osc_e = float(np.polyfit(np.log(dts_e), np.log(oscs_e), 1).item(0))
    return {
        'E0_aprox_mJ': e0_aprox * 1000,
        'oscilacion_relativa_max_aprox': osc_rel_base,
        'E0_invariante_mJ': e0_inv * 1000,
        'deriva_relativa_max_invariante': deriva_inv_base,
        'orden_reduccion_oscilacion_dt': orden_osc_e,
    }


def calcular_espectro_fft(senal, dt):
    N = len(senal)
    ventana = np.hanning(N)
    factor_coherente = np.mean(ventana)
    senal_win = (senal - np.mean(senal)) * ventana
    fft_vals = np.fft.rfft(senal_win)
    freqs = np.fft.rfftfreq(N, d=dt)
    amplitudes = (2.0 / N) * np.abs(fft_vals) / factor_coherente
    amplitudes.put(0, amplitudes.item(0) * 0.5)
    return freqs, amplitudes


def medir_frecuencia_pico(freqs, amps, f_teor, ventana_hz=25.0):
    """
    [CORRECCIÓN PUNTO 4 - Medición de picos FFT vs. frecuencias teóricas]
    Estima la frecuencia real de cada pico espectral (incluyendo armónicos altos
    desplazados por dispersión numérica) mediante interpolación parabólica logarítmica.
    """
    mask = np.abs(freqs - f_teor) <= ventana_hz
    idx_sub = np.flatnonzero(mask)
    k_loc = int(np.argmax(amps[idx_sub]))
    k = int(idx_sub.item(k_loc))
    if 0 < k < len(amps) - 1 and amps[k - 1] > 0 and amps[k] > 0 and amps[k + 1] > 0:
        y_m1 = np.log(amps[k - 1])
        y_0 = np.log(amps[k])
        y_p1 = np.log(amps[k + 1])
        denom = y_m1 - 2.0 * y_0 + y_p1
        delta = 0.5 * (y_m1 - y_p1) / denom if abs(denom) > 1e-12 else 0.0
        df = float(freqs.item(1) - freqs.item(0))
        return float(freqs[k] + delta * df), float(amps[k])
    return float(freqs[k]), float(amps[k])

def ejecutar_estudio_pulsacion(salida, figuras):
    Nx = 660
    dt = 1.0e-4
    t_total = 1.0
    n_pasos = int(round(t_total / dt))
    x = np.linspace(0, L, Nx + 1)

    casos_a = (
        {'etiqueta': 'a_1_2', 'nombre': '$a/L = 1/2$', 'frac': 0.5},
        {'etiqueta': 'a_1_3', 'nombre': '$a/L = 1/3$', 'frac': 1.0 / 3.0},
        {'etiqueta': 'a_2_5', 'nombre': '$a/L = 2/5$', 'frac': 0.4},
    )
    sensores_info = (
        {'id': 's_1_2', 'nombre': 'Sensor $x/L = 1/2$', 'frac': 0.5, 'idx': int(round(0.5 * Nx))},
        {'id': 's_1_3', 'nombre': 'Sensor $x/L = 1/3$', 'frac': 1.0 / 3.0, 'idx': int(round((1.0 / 3.0) * Nx))},
        {'id': 's_3_11', 'nombre': 'Sensor $x/L = 3/11$', 'frac': 3.0 / 11.0, 'idx': int(round((3.0 / 11.0) * Nx))},
    )
    indices_sensores = [s['idx'] for s in sensores_info]
    resumen_casos = {}
    tabla_coeficientes = []
    n_modos_tabla = 10
    bn_dict = {c['etiqueta']: coeficientes_fourier_triangular(n_modos_tabla, c['frac'] * L) for c in casos_a}

    for n_idx in range(n_modos_tabla):
        fn = (n_idx + 1) * C / (2.0 * L)
        tabla_coeficientes.append((
            n_idx + 1,
            fn,
            float(bn_dict['a_1_2'][n_idx]) * 1000,
            float(bn_dict['a_1_3'][n_idx]) * 1000,
            float(bn_dict['a_2_5'][n_idx]) * 1000,
        ))

    guardar_csv(
        salida / 'coeficientes_modales_Bn.csv',
        ('modo_n', 'frecuencia_Hz', 'Bn_a12_mm', 'Bn_a13_mm', 'Bn_a25_mm'),
        tabla_coeficientes,
    )

    resultados_sim = {}
    for caso in casos_a:
        a_val = caso['frac'] * L
        y0 = deformacion_triangular(x, a_val)
        sim = resolver_cuerda_implicita(y0, Nx, dt, n_pasos, indices_sensores=indices_sensores)
        x_sens = x[indices_sensores]
        y_ref_sens = solucion_analitica_triangular(x_sens, sim['t'], a_val, n_modos=200)
        rms_sensores = tuple(float(np.sqrt(np.mean((sim['sensores'][:, k] - y_ref_sens[:, k])**2))) for k in range(3))
        e0_analitica = energia_inicial_analitica(a_val)
        e0_discreta = float(sim['energia'].item(0))
        e0_inv = float(sim['energia_invariante'].item(0))
        osc_e = float(np.max(np.abs(sim['energia'] - e0_discreta)) / e0_discreta)
        deriva_inv = float(np.max(np.abs(sim['energia_invariante'] - e0_inv)) / e0_inv)

        guardar_csv(
            salida / f"senales_{caso['etiqueta']}.csv",
            ('t_s', 'y_x12_num_m', 'y_x13_num_m', 'y_x311_num_m', 'y_x12_ref_m', 'y_x13_ref_m', 'y_x311_ref_m'),
            np.column_stack((sim['t'], sim['sensores'], y_ref_sens)),
        )

        espectros = {}
        fft_cols = []
        for k, s_info in enumerate(sensores_info):
            freqs, amps = calcular_espectro_fft(sim['sensores'][:, k], dt)
            espectros[s_info['id']] = (freqs, amps)
            if k == 0:
                fft_cols.append(freqs)
            fft_cols.append(amps)

        guardar_csv(
            salida / f"fft_{caso['etiqueta']}.csv",
            ('frecuencia_Hz', 'amp_x12_m', 'amp_x13_m', 'amp_x311_m'),
            np.column_stack(fft_cols),
        )

        resultados_sim[caso['etiqueta']] = {
            't': sim['t'],
            'sensores': sim['sensores'],
            'y_ref_sens': y_ref_sens,
            'espectros': espectros,
        }

        resumen_casos[caso['etiqueta']] = {
            'a_sobre_L': caso['frac'],
            'energia_inicial_analitica_J': e0_analitica,
            'energia_inicial_discreta_J': e0_discreta,
            'energia_inicial_invariante_J': e0_inv,
            'oscilacion_energia_relativa': osc_e,
            'deriva_invariante_relativa': deriva_inv,
            'rms_vs_analitica_mm': tuple(r * 1000 for r in rms_sensores),
        }

    # [CORRECCIÓN REVISIÓN FINAL - Punto 3]
    # Se evalúan únicamente modos excitados en a/L=2/5 identificados sin solapamiento
    # (n = 1 a 16, hasta 800 Hz), evitando picos espurios de modos vecinos.
    y0_25 = deformacion_triangular(x, 0.4 * L)
    modos_eval = (1, 2, 4, 6, 8, 12, 16)
    dts_fft = (1.0e-4, 5.0e-5, 2.5e-5)
    espectros_dt_25 = {}
    for dt_k in dts_fft:
        np_k = int(round(t_total / dt_k))
        sim_k = resolver_cuerda_implicita(y0_25, Nx, dt_k, np_k, indices_sensores=indices_sensores)
        espectros_dt_25[dt_k] = calcular_espectro_fft(sim_k['sensores'][:, 2], dt_k)

    filas_picos = []
    for n_m in modos_eval:
        f_teor = n_m * C / (2.0 * L)
        f_100, _ = medir_frecuencia_pico(*espectros_dt_25[1.0e-4], f_teor, ventana_hz=25.0)
        f_50, _ = medir_frecuencia_pico(*espectros_dt_25[5.0e-5], f_teor, ventana_hz=25.0)
        f_25, _ = medir_frecuencia_pico(*espectros_dt_25[2.5e-5], f_teor, ventana_hz=25.0)
        filas_picos.append((n_m, f_teor, f_100, f_100 - f_teor, f_50, f_50 - f_teor, f_25, f_25 - f_teor))

    guardar_csv(
        salida / 'fft_picos_vs_dt.csv',
        ('modo_n', 'f_teor_Hz', 'f_dt100us_Hz', 'df_dt100us_Hz', 'f_dt50us_Hz', 'df_dt50us_Hz', 'f_dt25us_Hz', 'df_dt25us_Hz'),
        filas_picos,
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    ax0, ax1 = axes.flat
    modos_n = np.arange(1, n_modos_tabla + 1)
    ancho = 0.26
    ax0.bar(modos_n - ancho, np.abs(bn_dict['a_1_2']) * 1000, width=ancho, color='#174c70', label='$a/L = 1/2$')
    ax0.bar(modos_n, np.abs(bn_dict['a_1_3']) * 1000, width=ancho, color='#bb5533', label='$a/L = 1/3$')
    ax0.bar(modos_n + ancho, np.abs(bn_dict['a_2_5']) * 1000, width=ancho, color='#2e7d32', label='$a/L = 2/5$')
    ax0.set(xlabel='Modo normal $n$', ylabel='Amplitud modal $|B_n|$ (mm)',
            title='Excitación modal según pulsación', xticks=modos_n)
    ax0.legend(fontsize=8.5)
    ax0.grid(axis='y', alpha=0.25)

    # [CORRECCIÓN REVISIÓN FINAL - Punto 1]
    # Se unifica la comparación de energía inicial mostrando explícitamente tanto el
    # invariante discreto exacto E_tilde (4.95, 5.56, 5.15 mJ) como la aproximación
    # E_aprox (4.93, 5.53, 5.13 mJ) frente a la energía analítica E0(a).
    a_grid = np.linspace(0.08, 0.92, 200) * L
    ax1.plot(a_grid / L, energia_inicial_analitica(a_grid) * 1000, 'k-', lw=1.5, label='$E_0(a)$ analítica')
    for idx_c, (caso, col) in enumerate(zip(casos_a, ('#174c70', '#bb5533', '#2e7d32'))):
        e_inv = resumen_casos[caso['etiqueta']]['energia_inicial_invariante_J'] * 1000
        e_apr = resumen_casos[caso['etiqueta']]['energia_inicial_discreta_J'] * 1000
        ax1.plot(caso['frac'], e_inv, 'o', color=col, ms=7,
                 label=f"{caso['nombre']}: $\\tilde{{E}}={e_inv:.2f}$ mJ ($E_{{\\mathrm{{aprox}}}}={e_apr:.2f}$)")
        ax1.plot(caso['frac'], e_apr, 's', color=col, mfc='white', ms=6)
    ax1.set(xlabel='Posición relativa $a/L$', ylabel='Energía inicial (mJ)',
            title='Energía inicial: invariante $\\tilde{E}$ (●) y aprox. $E_{\\mathrm{aprox}}$ (□)')
    ax1.legend(fontsize=7.6, loc='upper center')
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figuras / 'fig3_excitacion_y_energia.pdf')
    fig.savefig(figuras / 'fig3_excitacion_y_energia.png')
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(10.5, 7.8), sharex=True, sharey='row')
    colores_sensor = ('#174c70', '#bb5533', '#2e7d32')
    f_modos = np.arange(1, 11) * C / (2.0 * L)
    for row, caso in enumerate(casos_a):
        et = caso['etiqueta']
        for col, s_info in enumerate(sensores_info):
            ax_ij = axes[row, col]
            freqs, amps = resultados_sim[et]['espectros'][s_info['id']]
            mask_f = freqs <= 520.0
            ax_ij.plot(freqs[mask_f], amps[mask_f] * 1000, color=colores_sensor[col], lw=1.2)
            for fm in f_modos:
                ax_ij.axvline(fm, color='0.75', ls=':', lw=0.7, zorder=0)
            ax_ij.grid(alpha=0.2)
            if row == 0:
                ax_ij.set_title(s_info['nombre'], fontsize=10, fontweight='bold')
            if col == 0:
                ax_ij.set_ylabel(f"{caso['nombre']}\nAmplitud FFT (mm)", fontsize=9)
            if row == 2:
                ax_ij.set_xlabel('Frecuencia $f$ (Hz)', fontsize=9)
            ax_ij.set_xlim(0, 520)
    fig.tight_layout()
    fig.savefig(figuras / 'fig4_espectros_observabilidad.pdf')
    fig.savefig(figuras / 'fig4_espectros_observabilidad.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    ax0, ax1 = axes.flat
    for dt_k, col, eti in (
        (1.0e-4, '#bb5533', '$\\Delta t = 100\\,\\mu$s ($\\sigma = 6{,}6$)'),
        (5.0e-5, '#174c70', '$\\Delta t = 50\\,\\mu$s ($\\sigma = 3{,}3$)'),
        (2.5e-5, '#2e7d32', '$\\Delta t = 25\\,\\mu$s ($\\sigma = 1{,}65$)'),
    ):
        fk, ak = espectros_dt_25[dt_k]
        mk = (fk >= 570.0) & (fk <= 820.0)
        ax0.plot(fk[mk], ak[mk] * 1e6, color=col, lw=1.25, label=eti)
    for n_m in (12, 13, 14, 16):
        ax0.axvline(n_m * 50.0, color='0.55', ls=':', lw=0.9)
    ax0.set(xlabel='Frecuencia $f$ (Hz)', ylabel='Amplitud FFT ($\\mu$m)',
            title='Corrimiento de picos ($n=12$ a $16$, $a/L=2/5$)', xlim=(570, 820))
    ax0.legend(fontsize=8.0, loc='upper right')
    ax0.grid(alpha=0.25)

    arr_picos = np.array(filas_picos)
    modos_p = arr_picos[:, 0]
    ax1.plot(modos_p, -arr_picos[:, 3], 'o-', color='#bb5533', lw=1.4, label='$\\Delta t = 100\\,\\mu$s')
    ax1.plot(modos_p, -arr_picos[:, 5], 's--', color='#174c70', lw=1.4, label='$\\Delta t = 50\\,\\mu$s')
    ax1.plot(modos_p, -arr_picos[:, 7], '^-', color='#2e7d32', lw=1.4, label='$\\Delta t = 25\\,\\mu$s')
    ax1.set(xlabel='Modo normal $n$', ylabel='Retardo de frecuencia $f_n^{\\mathrm{teor}} - f_n^{\\mathrm{FFT}}$ (Hz)',
            title='Reducción del atraso espectral al achicar $\\Delta t$')
    ax1.legend(fontsize=8.2, loc='upper left')
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(figuras / 'fig5_dispersion_fft_dt.pdf')
    fig.savefig(figuras / 'fig5_dispersion_fft_dt.png')
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.0), sharex=True, gridspec_kw={'height_ratios': (2.2, 1)})
    ax0, ax1 = axes.flat
    t_ms = resultados_sim['a_2_5']['t'] * 1000
    y_num = resultados_sim['a_2_5']['sensores'][:, 2] * 1000
    y_ref = resultados_sim['a_2_5']['y_ref_sens'][:, 2] * 1000
    mask_t = t_ms <= 80.0
    ax0.plot(t_ms[mask_t], y_ref[mask_t], 'k-', lw=1.5, label='Referencia analítica (200 modos)')
    ax0.plot(t_ms[mask_t], y_num[mask_t], '--', color='#2e7d32', lw=1.3, label='Esquema implícito ($N_x=660$)')
    ax0.set(ylabel='Desplazamiento (mm)', title='Señal en sensor no nodal $x/L = 3/11$ para $a/L = 2/5$',
            ylim=(-2.8, 4.3))
    ax0.legend(fontsize=8.5, loc='upper right')
    ax0.grid(alpha=0.25)
    ax1.plot(t_ms[mask_t], (y_num - y_ref)[mask_t], color='#bb5533', lw=1.0)
    ax1.axhline(0, color='0.5', lw=0.7)
    ax1.set(xlabel='Tiempo (ms)', ylabel='Numérico - Ref (mm)')
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figuras / 'fig6_comparacion_temporal.pdf')
    fig.savefig(figuras / 'fig6_comparacion_temporal.png')
    plt.close(fig)

    return resumen_casos


def guardar_csv(ruta, columnas, filas):
    with ruta.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        escritor.writerow(columnas)
        escritor.writerows(filas)


def ejecutar_todo():
    raiz = Path(__file__).resolve().parent.parent
    salida = raiz / 'resultados'
    figuras = raiz / 'figuras'
    salida.mkdir(exist_ok=True)
    figuras.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
    print('1. Ejecutando verificacion de modo sinusoidal...')
    res_verif = verificar_modo_unico(salida, figuras)
    print('2. Ejecutando verificacion de energia discreta...')
    res_energia = verificar_energia_discreta(salida, figuras)
    print('3. Ejecutando simulaciones de pulsacion y FFT...')
    res_casos = ejecutar_estudio_pulsacion(salida, figuras)
    resumen_total = {
        'parametros_fisicos': {'L_m': L, 'T_N': T_TENSION, 'mu_kg_m': MU, 'c_m_s': C, 'A_m': A_AMP},
        'verificacion_modo_unico': res_verif,
        'verificacion_energia': res_energia,
        'casos_pulsacion': res_casos,
    }
    (salida / 'resumen.json').write_text(json.dumps(resumen_total, indent=2) + '\n', encoding='utf-8')
    print('--- Simulacion completada con exito ---')
    print(json.dumps(resumen_total, indent=2))


if __name__ == '__main__':
    ejecutar_todo()

