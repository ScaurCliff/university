import re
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


def read_file(up):
    text = up.getvalue().decode("utf8", errors="ignore")
    rows = []
    for line in text.splitlines():
        parts = re.split(r"\s*;\s*|,?\s+", line.strip())
        if len(parts) == 1:
            parts = parts[0].split(",")
        if len(parts) < 2:
            continue
        try:
            T = float(parts[0].replace(",", "."))
            C = float(parts[1].replace(",", "."))
        except ValueError:
            continue
        if T > 0:
            rows.append((T, C))
    return np.array(rows)


def get_data():
    st.sidebar.markdown("### Дані C(T)")
    sources = ["Table II, V = 13,23 см³/моль", "Мій файл (T, C)"]
    mode = st.sidebar.radio("Джерело", sources, label_visibility="collapsed")
    if mode == sources[1]:
        up = st.sidebar.file_uploader("Два стовпці: T (К), C (Дж/(моль·К))", type=["txt", "csv", "dat"])
        if up is not None:
            a = read_file(up)
            if len(a) >= 4:
                return a[:, 0], a[:, 1], "ваш файл"
            st.sidebar.error("Не вдалося прочитати ≥ 4 точок")
    T, C = default_data()
    return T, C, "Table II (Fugate, Swenson), V = 13,23 см³/моль"


def page_about(T, C, src):
    st.title("Чисельне моделювання теплоємності кріокристалу неону")
    st.markdown("""
Інтерактивна версія чисельної частини курсової. Усі методи (трапеції, Сімпсон, Гаус–Лежандр, МНК) написані вручну у файлі `ne_numerics.py`;
SciPy використовується лише для перевірки.

| Розділ | Що рахується |
|---|---|
| 1 | $B$ у $C/T=BT^2$ чотирма способами та порівняння з Origin |
| 2 | Інтеграл Дебая: трапеції, Сімпсон, Гаус–Лежандр |
""")
    st.write(f"Зараз: **{src}**, {len(T)} точок, T = {T.min():g}…{T.max():g} К.")
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.plot(T**2, C / T, "o", ms=4)
    ax.set_xlabel("$T^2$, К²")
    ax.set_ylabel("$C/T$")
    show(fig)


def line(x, B):
    return B * x


def plot_fit(ax, x, y, B):
    xx = np.linspace(0, x.max(), 50)
    ax.plot(x, y, "o")
    ax.plot(xx, B * xx)
    ax.set_xlabel("$T^2$")
    ax.set_ylabel("$C/T$")


def plot_compare(ax, T, C):
    limits = sorted(ORIGIN)
    origin = []
    python = []
    for limit in limits:
        m = T**2 <= limit + 1e-9
        B, dB = nn.lsq_B(T[m], C[m])
        origin.append(ORIGIN[limit][0] * 1e3)
        python.append(B * 1e3)
    ax.plot(limits, origin, "s--", label="Origin")
    ax.plot(limits, python, "o-", label="Python")
    ax.set_xlabel("верхня межа $T^2$")
    ax.set_ylabel("$B\\cdot10^3$")
    ax.legend()


def page_lsq(T, C, src):
    st.header("1. МНК: коефіцієнт $B$ в Origin і Python")
    st.latex(r"\frac{C}{T}=BT^2,\quad B=\frac{\sum x_iy_i}{\sum x_i^2},\quad \Delta B=\sqrt{\frac{\sum(y_i-Bx_i)^2}{(N-1)\sum x_i^2}},\quad \Theta=\left(\frac{1943{,}8}{B}\right)^{1/3}")
    st.caption("x = T², y = C/T, вільний член = 0, без ваг.")
    tmax2 = st.select_slider("Верхня межа інтервалу T², К²", sorted(ORIGIN), value=64)
    m = T**2 <= tmax2 + 1e-9
    t, c = T[m], C[m]
    if m.sum() < 2:
        st.warning("Потрібно ≥ 2 точки")
        return
    B1, dB1 = nn.lsq_B(t, c)
    B2, dB2 = nn.lsq_normal_equations(t, c)
    x = t**2
    y = c / t
    B3 = np.linalg.lstsq(x.reshape(-1, 1), y, rcond=None)[0][0]
    p, cov = curve_fit(line, x, y, p0=[0.005])
    B4 = p[0]
    dB4 = float(np.sqrt(cov[0, 0]))
    st.dataframe({
        "Спосіб": ["пряма формула", "нормальні рівняння", "numpy.linalg.lstsq", "scipy curve_fit"],
        "B": [B1, B2, B3, B4],
        "ΔB": [dB1, dB2, np.nan, dB4],
    })
    cc = st.columns(4)
    cc[0].metric("N точок", int(m.sum()))
    cc[1].metric("B (Python)", f"{B1:.6f}")
    cc[2].metric("ε, %", f"{100*dB1/B1:.2f}")
    cc[3].metric("Θ, К", f"{nn.theta_from_B(B1):.2f}")
    if src.startswith("Table II"):
        Bo, dBo, eo = ORIGIN[tmax2]
        d = B1 - Bo
        text = f"Origin: B = {Bo}, ΔB = {dBo:.2e}, ε = {eo} %. Різниця Python − Origin = {d:+.1e}"
        if abs(d) > 5e-6:
            st.error(text + "  ← розбіжність!")
        else:
            st.success(text + "  (збіг у межах запису Origin)")
    if src.startswith("Table II"):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.5))
        plot_fit(left, x, y, B1)
        plot_compare(right, T, C)
    else:
        fig, left = plt.subplots(figsize=(5.5, 3.5))
        plot_fit(left, x, y, B1)
    show(fig)


def page_int(T, C, src):
    st.header("2. Інтеграл Дебая: три способи інтегрування")
    st.latex(r"C_V=9R\left(\frac{T}{\Theta}\right)^3\int_0^{\Theta/T}\frac{x^4e^x}{(e^x-1)^2}\,dx")
    st.caption("Методи: трапеції, Сімпсон, Гаус–Лежандр. Еталон: scipy.integrate.quad.")
    xm = st.slider("Верхня межа x_m = Θ/T", 2.0, 75.0, 15.0, 0.5)
    ref = quad(nn.debye_f, 0, xm, epsabs=1e-14, epsrel=1e-14, limit=500)[0]
    points = [5, 9, 17, 33, 65, 129, 257]
    trap_errors = []
    simp_errors = []
    gauss_errors = []
    for Nf in points:
        trap_errors.append(abs(nn.trapezoid(nn.debye_f, 0, xm, Nf - 1) - ref))
        simp_errors.append(abs(nn.simpson(nn.debye_f, 0, xm, Nf - 1) - ref))
        gauss_errors.append(abs(nn.gauss_legendre(nn.debye_f, 0, xm, Nf) - ref))
    st.write(f"Еталонне значення інтеграла: {ref:.12f}")
    st.dataframe({"N_f": points, "трапеції": trap_errors, "Сімпсон": simp_errors, "Гаус–Лежандр": gauss_errors})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.loglog(points, np.maximum(trap_errors, 1e-17), "o-", label="трапеції")
    ax.loglog(points, np.maximum(simp_errors, 1e-17), "o-", label="Сімпсон")
    ax.loglog(points, np.maximum(gauss_errors, 1e-17), "o-", label="Гаус–Лежандр")
    ax.set_xlabel("число обчислень функції $N_f$")
    ax.set_ylabel("|I − I_еталон|")
    ax.legend()
    show(fig)
    n = st.select_slider("Крок для оцінки Рунге: n", [16, 32, 64, 128, 256], value=64)
    show_runge("трапеції", nn.trapezoid, 2, xm, n, ref)
    show_runge("Сімпсон", nn.simpson, 4, xm, n, ref)


def show_runge(name, rule, order, xm, n, ref):
    I_h = rule(nn.debye_f, 0, xm, 2 * n)
    I_2h = rule(nn.debye_f, 0, xm, n)
    error = abs(I_h - ref)
    estimate = nn.richardson_error(I_h, I_2h, order)
    st.write(f"{name}: фактична похибка {error:.2e}; оцінка за Рунге |I₂ₕ−Iₕ|/{2**order - 1} = {estimate:.2e}")


def main():
    st.sidebar.title("Розділи")
    page = st.sidebar.radio("Розділ", SECTIONS, label_visibility="collapsed")
    T, C, src = get_data()
    if page == SECTIONS[0]:
        page_about(T, C, src)
    elif page == SECTIONS[1]:
        page_lsq(T, C, src)
    else:
        page_int(T, C, src)


main()
