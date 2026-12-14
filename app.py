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
SECTIONS = ["Про застосунок", "1. МНК: B в Origin і Python", "2. Інтеграл Дебая: три способи"]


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
Інтерактивна версія чисельної частини курсової. Усі методи (трапеції, Сімпсон, Гаус–Лежандр, МНК) написані вручну у файлі `ne_numerics.py`;
SciPy використовується лише для перевірки. Джерела алгоритмів: [NR] Press W. H. et al., *Numerical Recipes in C*, 2nd ed. (§4.1–4.2, 4.5, 15.4);
[Py] Березовський В. В. та ін., *Чисельні методи з прикладами реалізації мовою Python* (Умань, 2023).

| Розділ | Що рахується | Розділ курсової |
|---|---|---|
| 1 | $B$ у $C/T=BT^2$ чотирма способами та порівняння з Origin | 2.2.3, 3.1 |
| 2 | Інтеграл Дебая: трапеції, Сімпсон, Гаус–Лежандр | 2.2.1 |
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


def main():
    st.sidebar.title("Розділи")
    page = st.sidebar.radio("Розділ", SECTIONS, label_visibility="collapsed")
    T, C, src = get_data()
    {SECTIONS[0]: page_about, SECTIONS[1]: page_lsq, SECTIONS[2]: page_int}[page](T, C, src)


main()
