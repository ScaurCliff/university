"""Веб-застосунок до курсової «Чисельне моделювання низькотемпературної теплоємності кріокристалу неону».
Запуск: streamlit run app.py"""
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import curve_fit
import ne_numerics as nn

st.set_page_config(page_title="Теплоємність Ne: чисельні методи", page_icon="🧊", layout="wide")
plt.rcParams.update({"font.size": 10, "figure.dpi": 110})

ORIGIN = {144: (0.00466, 1.74e-4, 3.74), 100: (0.00513, 8.68e-5, 1.69), 81: (0.00531, 6.20e-5, 1.17), 64: (0.00540, 6.87e-5, 1.27),
          49: (0.00539, 1.01e-4, 1.88), 36: (0.00524, 1.30e-4, 2.48), 25: (0.00497, 1.33e-4, 2.68), 16: (0.00465, 1.01e-4, 2.16),
          9: (0.00408, 1.98e-5, 0.48), 4: (0.00422, 1.41e-5, 0.33)}
SECTIONS = ["Про застосунок", "1. МНК: B в Origin і Python", "2. Інтеграл Дебая: три способи", "3. Метод Ньютона: Θ_D(T)", "4. Перевірка на синтетичних даних"]


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


@st.cache_data
def default_data():
    T, C = nn.load_table("data/ne_data.txt")
    m = T > 0
    return T[m], C[m]


def get_data():
    st.sidebar.markdown("### Дані C(T)")
    mode = st.sidebar.radio("Джерело", ["Table II, V = 13,23 см³/моль", "Мій файл (T, C)"], label_visibility="collapsed")
    if mode.startswith("Мій"):
        up = st.sidebar.file_uploader("Два стовпці: T (К), C (Дж/(моль·К))", type=["txt", "csv", "dat"])
        if up is not None:
            rows = []
            for line in up.getvalue().decode("utf8", errors="ignore").splitlines():
                tok = [t for t in line.replace(";", " ").replace(",", ".").split() if t]
                try:
                    rows.append((float(tok[0]), float(tok[1])))
                except (ValueError, IndexError):
                    pass
            a = np.array(rows)
            if len(a) >= 4:
                a = a[(a[:, 0] > 0)]
                return a[:, 0], a[:, 1], "ваш файл"
            st.sidebar.error("Не вдалося прочитати ≥ 4 точок")
    T, C = default_data()
    return T, C, "Table II (Fugate, Swenson), V = 13,23 см³/моль"


def page_about(T, C, src):
    st.title("Чисельне моделювання теплоємності кріокристалу неону")
    st.markdown("""
Інтерактивна версія чисельної частини курсової. Усі методи (трапеції, Сімпсон, Гаус–Лежандр, Ньютон, бісекція, МНК) написані вручну у файлі `ne_numerics.py`;
SciPy використовується лише для перевірки. Джерела алгоритмів: [NR] Press W. H. et al., *Numerical Recipes in C*, 2nd ed. (§4.1–4.2, 4.5, 9.4, 15.4);
[Py] Березовський В. В. та ін., *Чисельні методи з прикладами реалізації мовою Python* (Умань, 2023).

| Розділ | Що рахується | Розділ курсової |
|---|---|---|
| 1 | $B$ у $C/T=BT^2$ чотирма способами та порівняння з Origin | 2.2.3, 3.1 |
| 2 | Інтеграл Дебая: трапеції, Сімпсон, Гаус–Лежандр | 2.2.1 |
| 3 | $\\Theta_D(T)$ за точками: метод Ньютона з аналітичною похідною | 2.2.2 |
| 4 | Перевірка на синтетичних даних з відомою відповіддю | 2.3 |
""")
    st.write(f"Зараз: **{src}**, {len(T)} точок, T = {T.min():g}…{T.max():g} К.")
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.plot(T**2, C / T, "o", ms=4)
    ax.set_xlabel("$T^2$, К²")
    ax.set_ylabel("$C/T$")
    show(fig)


def page_lsq(T, C, src):
    st.header("1. МНК: коефіцієнт $B$ в Origin і Python")
    st.latex(r"\frac{C}{T}=BT^2,\quad B=\frac{\sum x_iy_i}{\sum x_i^2},\quad \Delta B=\sqrt{\frac{\sum(y_i-Bx_i)^2}{(N-1)\sum x_i^2}},\quad \Theta=\left(\frac{1943{,}8}{B}\right)^{1/3}")
    st.caption("Формули: [NR, §15.4, с. 671–673], [Py, §4.4, с. 52–55]. x = T², y = C/T, вільний член = 0, без ваг.")
    tmax2 = st.select_slider("Верхня межа інтервалу T², К²", sorted(ORIGIN), value=64)
    m = T**2 <= tmax2 + 1e-9
    t, c = T[m], C[m]
    if m.sum() < 2:
        st.warning("Потрібно ≥ 2 точки")
        return
    B1, dB1 = nn.lsq_B(t, c)
    B2, dB2 = nn.lsq_normal_equations(t, c)
    B3 = np.linalg.lstsq((t**2).reshape(-1, 1), c / t, rcond=None)[0][0]
    p, cov = curve_fit(lambda x, B: B * x, t**2, c / t, p0=[0.005])
    st.dataframe({"Спосіб": ["пряма формула", "нормальні рівняння [NR 15.4]", "numpy.linalg.lstsq", "scipy curve_fit"], "B": [B1, B2, B3, p[0]],
                  "ΔB": [dB1, dB2, np.nan, float(np.sqrt(cov[0, 0]))]})
    cc = st.columns(4)
    cc[0].metric("N точок", int(m.sum()))
    cc[1].metric("B (Python)", f"{B1:.6f}")
    cc[2].metric("ε, %", f"{100*dB1/B1:.2f}")
    cc[3].metric("Θ, К", f"{nn.theta_from_B(B1):.2f}")
    if src.startswith("Table II"):
        Bo, dBo, eo = ORIGIN[tmax2]
        d = B1 - Bo
        (st.error if abs(d) > 1e-5 else st.success)(f"Origin: B = {Bo}, ΔB = {dBo:.2e}, ε = {eo} %. Різниця Python − Origin = {d:+.1e}" + ("  ← розбіжність!" if abs(d) > 1e-5 else "  (збіг у межах запису Origin)"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(t**2, c / t, "o")
    xx = np.linspace(0, t.max() ** 2, 50)
    ax[0].plot(xx, B1 * xx)
    ax[0].set_xlabel("$T^2$")
    ax[0].set_ylabel("$C/T$")
    if src.startswith("Table II"):
        ks = sorted(ORIGIN)
        ax[1].plot(ks, [ORIGIN[k][0] * 1e3 for k in ks], "s--", label="Origin")
        ax[1].plot(ks, [nn.lsq_B(T[T**2 <= k + 1e-9], C[T**2 <= k + 1e-9])[0] * 1e3 for k in ks], "o-", label="Python")
        ax[1].set_xlabel("верхня межа $T^2$")
        ax[1].set_ylabel("$B\\cdot10^3$")
        ax[1].legend()
    show(fig)


def page_int(T, C, src):
    st.header("2. Інтеграл Дебая: три способи інтегрування")
    st.latex(r"C_V=9R\left(\frac{T}{\Theta}\right)^3\int_0^{\Theta/T}\frac{x^4e^x}{(e^x-1)^2}\,dx")
    st.caption("Трапеції: [NR, с. 133, (4.1.11)]; Сімпсон: [NR, с. 134, (4.1.13)], [Py, с. 68]; Гаус–Лежандр: [NR, с. 147–152, gauleg]. Еталон: scipy.integrate.quad.")
    xm = st.slider("Верхня межа x_m = Θ/T", 2.0, 75.0, 15.0, 0.5)
    ref = quad(lambda x: float(nn.debye_f(x)), 0, xm, epsabs=1e-14, epsrel=1e-14, limit=500)[0]
    rows = []
    for Nf in (5, 9, 17, 33, 65, 129, 257):
        rows.append((Nf, abs(nn.trapezoid(nn.debye_f, 0, xm, Nf - 1) - ref), abs(nn.simpson(nn.debye_f, 0, xm, Nf - 1) - ref), abs(nn.gauss_legendre(nn.debye_f, 0, xm, Nf) - ref)))
    a = np.array(rows)
    st.write(f"Еталонне значення інтеграла: {ref:.12f}")
    st.dataframe({"N_f": a[:, 0].astype(int), "трапеції": a[:, 1], "Сімпсон": a[:, 2], "Гаус–Лежандр": a[:, 3]})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, nme in zip((1, 2, 3), ("трапеції", "Сімпсон", "Гаус–Лежандр")):
        ax.loglog(a[:, 0], np.maximum(a[:, k], 1e-17), "o-", label=nme)
    ax.set_xlabel("число обчислень функції $N_f$")
    ax.set_ylabel("|I − I_еталон|")
    ax.legend()
    show(fig)
    n = st.select_slider("Крок для оцінки Рунге: n", [16, 32, 64, 128, 256], value=64)
    for nme, f_, o in (("трапеції", nn.trapezoid, 2), ("Сімпсон", nn.simpson, 4)):
        Ih, I2h = f_(nn.debye_f, 0, xm, 2 * n), f_(nn.debye_f, 0, xm, n)
        st.write(f"{nme}: фактична похибка {abs(Ih-ref):.2e}; оцінка за Рунге |I₂ₕ−Iₕ|/{2**o-1} = {nn.richardson_error(Ih, I2h, o):.2e}  [Py, (5.2.7), (5.2.14)]")


def page_newton(T, C, src):
    st.header("3. Метод Ньютона: $\\Theta_D(T)$ за точками")
    st.latex(r"g(\Theta)=C_V(T,\Theta)-C_{exp}=0,\quad \Theta_{k+1}=\Theta_k-\frac{g(\Theta_k)}{g'(\Theta_k)},\quad \frac{\partial C_V}{\partial\Theta}=-\frac{3C_V}{\Theta}+\frac{9R}{T}\left(\frac{T}{\Theta}\right)^3 f\!\left(\frac{\Theta}{T}\right)")
    st.caption("[NR, §9.4, с. 362–366: метод Ньютона–Рафсона, rtnewt; аналітична похідна]; [Py, §2.3, с. 20–22]. Контроль — бісекція [Py, §2.2].")
    i = st.slider("Номер точки", 0, len(T) - 1, min(len(T) - 1, 4))
    th, h = nn.theta_from_point(T[i], C[i])
    g = lambda x: nn.cv_debye(T[i], x) - C[i]
    tb, nb = nn.bisect(g, 10.0, 400.0, 1e-10)
    cc = st.columns(4)
    cc[0].metric("T, К", f"{T[i]:g}")
    cc[1].metric("Θ (Ньютон)", f"{th:.6f}", f"{len(h)-1} ітер.")
    cc[2].metric("Θ (бісекція)", f"{tb:.6f}", f"{nb} ітер.")
    cc[3].metric("Θ з закону T³", f"{h[0]:.3f}")
    st.dataframe({"k": list(range(len(h))), "Θ_k": h, "g(Θ_k)": [g(x) for x in h], "|Θ_k − Θ*|": [abs(x - th) for x in h]})
    rows = []
    for t, c in zip(T, C):
        r, hh = nn.theta_from_point(t, c)
        rows.append((t, r, len(hh) - 1))
    a = np.array(rows)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(a[:, 0], a[:, 1], "o-", ms=4)
    ax.set_xlabel("T, К")
    ax.set_ylabel("Θ_D(T), К")
    ax.set_title("Температура Дебая за точками")
    show(fig)
    st.write(f"Мінімум Θ_D = {a[:,1].min():.2f} К при T = {a[a[:,1].argmin(),0]:g} К; середня кількість ітерацій Ньютона {a[:,2].mean():.1f}.")
    st.dataframe({"T, К": a[:, 0], "Θ_D, К": a[:, 1], "ітерацій": a[:, 2].astype(int)})


def page_syn(T, C, src):
    st.header("4. Перевірка на синтетичних даних")
    st.caption("Дані моделі Дебая з відомим Θ у тих самих точках T; код має відновити Θ і показати, що для чистого Дебая B зі зростанням інтервалу спадає.")
    c = st.columns(3)
    th_true = c[0].slider("Θ (істинне), К", 40.0, 120.0, 77.0, 0.5)
    noise = c[1].slider("Шум, %", 0.0, 3.0, 0.5, 0.1)
    seed = c[2].number_input("Seed", 0, 1000, 7)
    Cs = np.array([nn.cv_debye(t, th_true) for t in T])
    rng = np.random.default_rng(int(seed))
    Cn = Cs * (1 + noise / 100 * rng.standard_normal(len(T)))
    ths = [nn.theta_from_point(t, cc)[0] for t, cc in zip(T, Cn)]
    st.write(f"Θ_D за точками (метод Ньютона): середнє {np.mean(ths):.3f} ± {np.std(ths):.3f} К (істинне {th_true}).")
    ks = sorted(ORIGIN)
    rows = []
    for k in ks:
        m = T**2 <= k + 1e-9
        if m.sum() >= 2:
            rows.append((k, int(m.sum()), nn.lsq_B(T[m], Cs[m])[0], nn.theta_from_B(nn.lsq_B(T[m], Cs[m])[0]), nn.lsq_B(T[m], Cn[m])[0]))
    a = np.array(rows)
    st.dataframe({"T²_max": a[:, 0].astype(int), "N": a[:, 1].astype(int), "B (Дебай, без шуму)": a[:, 2], "Θ, К": a[:, 3], "B (з шумом)": a[:, 4]})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(a[:, 0], a[:, 2] * 1e3, "^-.", label="модель Дебая")
    ax.plot(a[:, 0], a[:, 4] * 1e3, "o", label="з шумом")
    if src.startswith("Table II"):
        ax.plot(ks, [nn.lsq_B(T[T**2 <= k + 1e-9], C[T**2 <= k + 1e-9])[0] * 1e3 for k in ks], "s-", label="експеримент")
    ax.set_xlabel("верхня межа $T^2$, К²")
    ax.set_ylabel("$B\\cdot10^3$")
    ax.legend()
    show(fig)


def main():
    st.sidebar.title("Розділи")
    page = st.sidebar.radio("Розділ", SECTIONS, label_visibility="collapsed")
    T, C, src = get_data()
    {SECTIONS[0]: page_about, SECTIONS[1]: page_lsq, SECTIONS[2]: page_int, SECTIONS[3]: page_newton, SECTIONS[4]: page_syn}[page](T, C, src)


main()
