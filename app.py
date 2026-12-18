import re
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.integrate import quad
from scipy.optimize import curve_fit
import ne_numerics as nn

st.set_page_config(page_title="Теплоємність Ne: чисельні методи", page_icon="🧊", layout="wide")

ORIGIN = {144: (0.00466, 1.74e-4, 3.74), 100: (0.00513, 8.68e-5, 1.69), 81: (0.00531, 6.20e-5, 1.17), 64: (0.00540, 6.87e-5, 1.27),
          49: (0.00539, 1.01e-4, 1.88), 36: (0.00524, 1.30e-4, 2.48), 25: (0.00497, 1.33e-4, 2.68), 16: (0.00465, 1.01e-4, 2.16),
          9: (0.00408, 1.98e-5, 0.48), 4: (0.00422, 1.41e-5, 0.33)}
SECTIONS = ["Про застосунок", "1. МНК: B в Origin і Python", "2. Інтеграл Дебая: три способи"]


def add_line_hover(fig):
    """Невидимі густі точки на лініях, щоб підказка працювала на всій лінії (≈ значення)."""
    xlog = fig.layout.xaxis.type == "log"
    ylog = fig.layout.yaxis.type == "log"
    extra = []
    for tr in fig.data:
        if tr.mode is None or "lines" not in tr.mode or len(tr.x) < 2:
            continue
        x = np.asarray(tr.x, dtype=float)
        y = np.asarray(tr.y, dtype=float)
        u = np.log10(x) if xlog else x
        v = np.log10(y) if ylog else y
        uu = np.linspace(u.min(), u.max(), 300)
        vv = np.interp(uu, u, v)
        xx = 10**uu if xlog else uu
        yy = 10**vv if ylog else vv
        extra.append(go.Scatter(x=xx, y=yy, mode="markers", marker=dict(size=14, opacity=0), showlegend=False,
                                name=tr.name, hovertemplate="x ≈ %{x:.4g}<br>y ≈ %{y:.4g}<extra>%{fullData.name}</extra>"))
    fig.add_traces(extra)


def show(fig):
    add_line_hover(fig)
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), hovermode="closest", hoverdistance=40,
                      legend=dict(orientation="h", y=1.12))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def sci(v, d=2):
    """3,25·10⁻⁶ як у курсовій."""
    if v is None or v != v:
        return ""
    if v == 0:
        return "0"
    m, e = f"{v:.{d}e}".split("e")
    return f"{m.replace('.', ',')}·10{str(int(e)).translate(SUP)}"


def sci_cols(rows, skip=1, d=2):
    return {k: ([sci(v, d) for v in vals] if i >= skip else vals) for i, (k, vals) in enumerate(rows.items())}


HOVER = "x = %{x:.6g}<br>y = %{y:.6g}<extra>%{fullData.name}</extra>"


def scatter(x, y, name, mode="markers", dash=None, symbol="circle"):
    return go.Scatter(x=x, y=y, mode=mode, name=name, hovertemplate=HOVER,
                      line=dict(dash=dash) if dash else None, marker=dict(symbol=symbol, size=7))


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
    fig = go.Figure(scatter(T**2, C / T, "дані"))
    fig.update_layout(xaxis_title="T², К²", yaxis_title="C/T", height=350, showlegend=False)
    show(fig)


def line(x, B):
    return B * x


def fit_traces(x, y, B):
    xx = np.linspace(0, x.max(), 50)
    return [scatter(x, y, "дані"), scatter(xx, B * xx, "фіт", mode="lines")]


def compare_traces(T, C):
    limits = sorted(ORIGIN)
    origin = []
    python = []
    for limit in limits:
        m = T**2 <= limit + 1e-9
        B, dB = nn.lsq_B(T[m], C[m])
        origin.append(ORIGIN[limit][0] * 1e3)
        python.append(B * 1e3)
    return [scatter(limits, origin, "Origin", mode="lines+markers", dash="dash", symbol="square"),
            scatter(limits, python, "Python", mode="lines+markers")]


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
    f1 = go.Figure(fit_traces(x, y, B1))
    f1.update_layout(xaxis_title="T²", yaxis_title="C/T", title="Апроксимація", height=360)
    if src.startswith("Table II"):
        c1, c2 = st.columns(2)
        with c1:
            show(f1)
        with c2:
            f2 = go.Figure(compare_traces(T, C))
            f2.update_layout(xaxis_title="верхня межа T²", yaxis_title="B·10³", title="Origin і Python", height=360)
            show(f2)
    else:
        show(f1)


def page_int(T, C, src):
    st.header("2. Інтеграл Дебая: три способи інтегрування")
    st.latex(r"C_V=9R\left(\frac{T}{\Theta}\right)^3\int_0^{\Theta/T}\frac{x^4e^x}{(e^x-1)^2}\,dx")
    st.caption("Методи: трапеції, Сімпсон, Гаус–Лежандр. Еталон: scipy.integrate.quad.")
    c1, c2 = st.columns(2)
    theta = c1.slider("Θ, К", 10.0, 200.0, 77.0, 0.5)
    Tk = c2.select_slider("T, К", [1.0, 2.0, 5.0, 10.0, 20.0, 37.3], value=5.0)
    xm = min(theta / Tk, 60.0)
    st.write(f"Верхня межа x_m = Θ/T = {theta / Tk:.2f}" + (" (обмежено до 60)" if theta / Tk > 60 else ""))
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
    st.dataframe(sci_cols({"N_f": points, "трапеції": trap_errors, "Сімпсон": simp_errors, "Гаус–Лежандр": gauss_errors}), hide_index=True)
    fig = go.Figure([scatter(points, np.maximum(trap_errors, 1e-17), "трапеції", "lines+markers"),
                     scatter(points, np.maximum(simp_errors, 1e-17), "Сімпсон", "lines+markers"),
                     scatter(points, np.maximum(gauss_errors, 1e-17), "Гаус–Лежандр", "lines+markers")])
    fig.update_layout(xaxis_title="число обчислень функції N_f", yaxis_title="|I − I_еталон|", height=380)
    fig.update_xaxes(type="log", tickmode="array", tickvals=points, ticktext=[str(p) for p in points],
                     minor=dict(showgrid=False, ticks=""))
    fig.update_yaxes(type="log", exponentformat="power")
    show(fig)
    st.subheader("Фактична похибка та оцінка за правилом Рунге")
    st.caption("n — кількість підінтервалів дрібного кроку; оцінка = |I₂ₕ − Iₕ| / (2^p − 1), p = 2 (трапеції), 4 (Сімпсон).")
    rows = {"n (дрібний крок)": [], "Трапеції: фактична": [], "Трапеції: оцінка Рунге": [],
            "Сімпсон: фактична": [], "Сімпсон: оцінка Рунге": []}
    for n in [32, 64, 128, 256]:
        rows["n (дрібний крок)"].append(n)
        for name, rule, order in [("Трапеції", nn.trapezoid, 2), ("Сімпсон", nn.simpson, 4)]:
            I_h = rule(nn.debye_f, 0, xm, n)
            I_2h = rule(nn.debye_f, 0, xm, n // 2)
            rows[name + ": фактична"].append(abs(I_h - ref))
            rows[name + ": оцінка Рунге"].append(nn.runge_error(I_h, I_2h, order))
    st.dataframe(sci_cols(rows), hide_index=True)

    st.subheader("Відносна похибка інтеграла при 33 вузлах для температур експерименту")
    st.caption(f"Θ = {theta:g} К береться з повзунка вище.")
    rows = {"T, К": [], "Θ/T": [], "Трапеції": [], "Сімпсон": [], "Гаус–Лежандр": []}
    for Tk in [1.0, 2.0, 5.0, 10.0, 20.0, 37.3]:
        x_m = min(theta / Tk, 60.0)
        r = quad(nn.debye_f, 0, x_m, epsabs=1e-14, epsrel=1e-14, limit=500)[0]
        rows["T, К"].append(Tk)
        rows["Θ/T"].append(theta / Tk)
        rows["Трапеції"].append(abs(nn.trapezoid(nn.debye_f, 0, x_m, 32) - r) / r)
        rows["Сімпсон"].append(abs(nn.simpson(nn.debye_f, 0, x_m, 32) - r) / r)
        rows["Гаус–Лежандр"].append(abs(nn.gauss_legendre(nn.debye_f, 0, x_m, 33) - r) / r)
    rows["Θ/T"] = [f"{v:.1f}".replace(".", ",") for v in rows["Θ/T"]]
    st.dataframe(sci_cols(rows, skip=2, d=1), hide_index=True)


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
