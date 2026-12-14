"""Чисельні методи для обробки теплоємності неону (курсова робота).
Усі методи написано вручну на NumPy; SciPy використовується лише для перевірки.
Джерела (номери — як у списку використаних джерел курсової):
  [NR] = [5]  Press W.H. et al. Numerical Recipes in C, 2nd ed., 1992.
  [Py] = [7]  Березовський В.В., Ковальов Л.О., Медведєва М.О. Чисельні методи з прикладами реалізації мовою Python. Умань, 2023.
"""
import numpy as np

R = 8.314462618                  # газова стала, Дж/(моль·К)
K3 = 12 * np.pi**4 / 5 * R       # B = K3 / Θ³  (закон Дебая C = B T³), Дж·К²/моль


# %% 1. Дані
def load_table(path):
    """Читає два стовпці T, C; рядки з '#' ігноруються."""
    T, C = np.loadtxt(path, unpack=True)
    return T, C


# %% 2. Підінтегральна функція Дебая та три способи інтегрування
def debye_f(x):
    """f(x) = x^4 e^x / (e^x - 1)^2 у стійкій формі x^4 e^-x / (1 - e^-x)^2.
    При x -> 0 функція прямує до x^2 (0/0 у прямій формі), при великих x e^x переповнює double."""
    x = np.asarray(x, dtype=float)
    x = np.where(x < 1e-8, 1e-8, x)
    e = np.exp(-x)
    return x**4 * e / (1.0 - e) ** 2


def trapezoid(f, a, b, n):
    """Складена формула трапецій, [NR, ф. (4.1.11), с. 133], [Py, ф. (5.2.8), с. 66].
    ∫ f dx ≈ h [f0/2 + f1 + ... + f_{n-1} + f_n/2];  похибка O(h²)."""
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])


def simpson(f, a, b, n):
    """Складена формула Сімпсона, [NR, ф. (4.1.13), с. 134], [Py, ф. (5.2.12), с. 68].
    ∫ f dx ≈ h/3 [f0 + 4 f1 + 2 f2 + ... + 4 f_{n-1} + f_n], n — парне;  похибка O(h⁴)."""
    if n % 2:
        n += 1
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())


def gauleg(n, x1=-1.0, x2=1.0, eps=3e-14):
    """Вузли та ваги Гауса–Лежандра для n точок на [x1, x2]; алгоритм gauleg з [NR, с. 152]:
    початкове наближення кореня полінома Лежандра P_n та його уточнення методом Ньютона,
    вага w_j = 2 / ((1 - x_j²) [P_n'(x_j)]²), ф. (4.5.16)."""
    m = (n + 1) // 2
    xm, xl = 0.5 * (x2 + x1), 0.5 * (x2 - x1)
    x, w = np.zeros(n), np.zeros(n)
    for i in range(m):
        z = np.cos(np.pi * (i + 0.75) / (n + 0.5))
        while True:
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):                 # рекурентне співвідношення (4.5.10)
                p3, p2 = p2, p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)    # P_n'(z)
            z1 = z
            z = z1 - p1 / pp                          # крок Ньютона
            if abs(z - z1) < eps:
                break
        x[i], x[n - 1 - i] = xm - xl * z, xm + xl * z
        w[i] = w[n - 1 - i] = 2.0 * xl / ((1.0 - z * z) * pp * pp)
    return x, w


def gauss_legendre(f, a, b, n):
    """∫_a^b f dx ≈ Σ w_j f(x_j), [NR, ф. (4.5.17), с. 151]."""
    x, w = gauleg(n, a, b)
    return float(np.sum(w * f(x)))


def richardson_error(I_h, I_2h, order):
    """Оцінка похибки за правилом Рунге: R ≈ |I_2h - I_h| / (2^p - 1);
    p=2 (трапеції): ф. (5.2.7) [Py, с. 65];  p=4 (Сімпсон): ф. (5.2.14) [Py, с. 68]."""
    return abs(I_2h - I_h) / (2**order - 1)


# %% 3. Теплоємність за повною формулою Дебая та її похідна за Θ
def debye_integral(xm, method="simpson", n=None):
    """I(xm) = ∫_0^xm f(x) dx. Верхня межа обрізається на x=60: f(60) ~ 1e-20."""
    xm = min(xm, 60.0)
    if method == "simpson":
        return simpson(debye_f, 0.0, xm, n or max(200, 2 * int(10 * xm)))
    if method == "trapezoid":
        return trapezoid(debye_f, 0.0, xm, n or max(200, 2 * int(10 * xm)))
    return gauss_legendre(debye_f, 0.0, xm, n or 64)


def cv_debye(T, theta, method="simpson", n=None):
    """C_V(T) = 9R (T/Θ)³ ∫_0^{Θ/T} f(x) dx, Дж/(моль·К)."""
    return 9.0 * R * (T / theta) ** 3 * debye_integral(theta / T, method, n)


def dcv_dtheta(T, theta, method="simpson", n=None):
    """Аналітична похідна ∂C_V/∂Θ = -3 C_V/Θ + 9R (T/Θ)³ f(Θ/T)/T (потрібна для методу Ньютона)."""
    C = cv_debye(T, theta, method, n)
    return -3.0 * C / theta + 9.0 * R * (T / theta) ** 3 * float(debye_f(theta / T)) / T


# %% 4. Метод Ньютона для Θ_D(T): C_Debye(T, Θ) = C_exp
def newton(g, dg, x0, tol=1e-10, itmax=50):
    """Метод Ньютона–Рафсона x_{k+1} = x_k - g(x_k)/g'(x_k), [NR, ф. (9.4.4), с. 364; rtnewt, с. 365–366],
    [Py, ф. (2.3.1), с. 20; лістинг 4, с. 22]. Повертає корінь і історію ітерацій."""
    x, hist = x0, [x0]
    for _ in range(itmax):
        d = dg(x)
        if abs(d) < 1e-14:
            raise ValueError("g'(x) ~ 0: метод Ньютона не застосовний")
        dx = g(x) / d
        x -= dx
        hist.append(x)
        if abs(dx) < tol:
            break
    return x, hist


def bisect(g, a, b, tol=1e-10):
    """Бісекція [Py, §2.2, с. 18–20] — контроль для методу Ньютона."""
    fa = g(a)
    n = 0
    while b - a > tol:
        m = 0.5 * (a + b)
        fm = g(m)
        n += 1
        if fa * fm <= 0:
            b = m
        else:
            a, fa = m, fm
    return 0.5 * (a + b), n


def theta_from_point(T, C, method="simpson"):
    """Θ_D(T) за однією точкою (T, C). Початкове наближення — з закону T³: Θ0 = T (K3/C)^{1/3}."""
    g = lambda th: cv_debye(T, th, method) - C
    dg = lambda th: dcv_dtheta(T, th, method)
    th0 = T * (K3 / C) ** (1 / 3)
    return newton(g, dg, th0)


# %% 5. Метод найменших квадратів: нормальні рівняння [NR, §15.4, с. 671–673], [Py, §4.4, с. 52–55]
def lsq_B(T, C):
    """C/T = B T²: B = Σ x y / Σ x², ΔB = sqrt(Σ (y - B x)² / ((N-1) Σ x²))."""
    x, y = T**2, C / T
    B = (x * y).sum() / (x * x).sum()
    dB = np.sqrt(((y - B * x) ** 2).sum() / ((len(x) - 1) * (x * x).sum()))
    return B, dB


def lsq_normal_equations(T, C):
    """Те саме в матричному вигляді [NR, ф. (15.4.4)–(15.4.15)]: A = X (стовпець T²), α = AᵀA, β = Aᵀy,
    α a = β, коваріація C = α⁻¹; σ² оцінюється за залишками, [NR, ф. (15.1.6), с. 661]."""
    A = (T**2).reshape(-1, 1)
    y = C / T
    alpha, beta = A.T @ A, A.T @ y
    a = np.linalg.solve(alpha, beta)
    s2 = ((y - A @ a) ** 2).sum() / (len(y) - A.shape[1])
    cov = s2 * np.linalg.inv(alpha)
    return float(a[0]), float(np.sqrt(cov[0, 0]))


def theta_from_B(B):
    """Θ_D = (K3/B)^{1/3}, K3 = 12π⁴R/5 ≈ 1943,8."""
    return (K3 / B) ** (1.0 / 3.0)
