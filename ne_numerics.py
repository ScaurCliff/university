import numpy as np

R = 8.314462618
K3 = 12 * np.pi**4 / 5 * R


def load_table(path):
    T, C = np.loadtxt(path, unpack=True)
    return T, C


def debye_f(x):
    x = np.asarray(x, dtype=float)
    x = np.where(x < 1e-8, 1e-8, x)
    return x**4 * np.exp(-x) / np.expm1(-x) ** 2


def trapezoid(f, a, b, n):
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h * (0.5 * y[0] + y[1:-1].sum() + 0.5 * y[-1])


def simpson(f, a, b, n):
    if n % 2:
        n += 1
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())


def gauleg(n, x1=-1.0, x2=1.0, eps=3e-14):
    m = (n + 1) // 2
    xm, xl = 0.5 * (x2 + x1), 0.5 * (x2 - x1)
    x, w = np.zeros(n), np.zeros(n)
    for i in range(m):
        z = np.cos(np.pi * (i + 0.75) / (n + 0.5))
        while True:
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):
                p3, p2 = p2, p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            z1 = z
            z = z1 - p1 / pp
            if abs(z - z1) < eps:
                break
        x[i], x[n - 1 - i] = xm - xl * z, xm + xl * z
        w[i] = w[n - 1 - i] = 2.0 * xl / ((1.0 - z * z) * pp * pp)
    return x, w


def gauss_legendre(f, a, b, n):
    x, w = gauleg(n, a, b)
    return float(np.sum(w * f(x)))


def richardson_error(I_h, I_2h, order):
    return abs(I_2h - I_h) / (2**order - 1)


def debye_integral(xm, method="simpson", n=None):
    xm = min(xm, 60.0)
    if method == "simpson":
        return simpson(debye_f, 0.0, xm, n or max(200, 2 * int(10 * xm)))
    if method == "trapezoid":
        return trapezoid(debye_f, 0.0, xm, n or max(200, 2 * int(10 * xm)))
    return gauss_legendre(debye_f, 0.0, xm, n or 64)


def cv_debye(T, theta, method="simpson", n=None):
    return 9.0 * R * (T / theta) ** 3 * debye_integral(theta / T, method, n)


def lsq_B(T, C):
    x, y = T**2, C / T
    B = (x * y).sum() / (x * x).sum()
    dB = np.sqrt(((y - B * x) ** 2).sum() / ((len(x) - 1) * (x * x).sum()))
    return B, dB


def lsq_normal_equations(T, C):
    A = (T**2).reshape(-1, 1)
    y = C / T
    alpha, beta = A.T @ A, A.T @ y
    a = np.linalg.solve(alpha, beta)
    s2 = ((y - A @ a) ** 2).sum() / (len(y) - A.shape[1])
    cov = s2 * np.linalg.inv(alpha)
    return float(a[0]), float(np.sqrt(cov[0, 0]))


def theta_from_B(B):
    return (K3 / B) ** (1.0 / 3.0)
