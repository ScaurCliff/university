import numpy as np

R = 8.314462618
K3 = 12 * np.pi**4 / 5 * R


def load_table(path):
    T, C = np.loadtxt(path, unpack=True)
    return T, C


def debye_f(x):
    x = np.asarray(x, dtype=float)
    x = np.maximum(x, 1e-8)
    top = x**4 * np.exp(-x)
    bottom = np.expm1(-x) ** 2
    return top / bottom


def trapezoid(f, a, b, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    ends = 0.5 * y[0] + 0.5 * y[-1]
    middle = y[1:-1].sum()
    return h * (ends + middle)


def simpson(f, a, b, n):
    if n % 2 == 1:
        n = n + 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    ends = y[0] + y[-1]
    odd = y[1:-1:2].sum()
    even = y[2:-1:2].sum()
    return h / 3 * (ends + 4 * odd + 2 * even)


def legendre(n, z):
    p = 1.0
    p_prev = 0.0
    for j in range(1, n + 1):
        p_old = p_prev
        p_prev = p
        p = ((2 * j - 1) * z * p_prev - (j - 1) * p_old) / j
    derivative = n * (z * p - p_prev) / (z * z - 1)
    return p, derivative


def gauleg(n, x1=-1.0, x2=1.0, eps=3e-14):
    center = (x2 + x1) / 2
    half = (x2 - x1) / 2
    x = np.zeros(n)
    w = np.zeros(n)
    for i in range((n + 1) // 2):
        z = np.cos(np.pi * (i + 0.75) / (n + 0.5))
        while True:
            p, derivative = legendre(n, z)
            z_old = z
            z = z_old - p / derivative
            if abs(z - z_old) < eps:
                break
        weight = 2 * half / ((1 - z * z) * derivative * derivative)
        x[i] = center - half * z
        x[n - 1 - i] = center + half * z
        w[i] = weight
        w[n - 1 - i] = weight
    return x, w


def gauss_legendre(f, a, b, n):
    x, w = gauleg(n, a, b)
    return float(np.sum(w * f(x)))


def richardson_error(I_h, I_2h, order):
    return abs(I_2h - I_h) / (2**order - 1)


def debye_integral(xm, method="simpson", n=None):
    xm = min(xm, 60.0)
    if method == "simpson":
        rule = simpson
    elif method == "trapezoid":
        rule = trapezoid
    else:
        rule = gauss_legendre
    if not n:
        if rule == gauss_legendre:
            n = 64
        else:
            n = max(200, 2 * int(10 * xm))
    return rule(debye_f, 0.0, xm, n)


def cv_debye(T, theta, method="simpson", n=None):
    integral = debye_integral(theta / T, method, n)
    return 9 * R * (T / theta) ** 3 * integral


def lsq_B(T, C):
    x = T**2
    y = C / T
    sum_xy = (x * y).sum()
    sum_xx = (x * x).sum()
    B = sum_xy / sum_xx
    residuals = y - B * x
    dB = np.sqrt((residuals**2).sum() / ((len(x) - 1) * sum_xx))
    return B, dB


def lsq_normal_equations(T, C):
    A = (T**2).reshape(-1, 1)
    y = C / T
    alpha = A.T @ A
    beta = A.T @ y
    a = np.linalg.solve(alpha, beta)
    residuals = y - A @ a
    variance = (residuals**2).sum() / (len(y) - 1)
    covariance = variance * np.linalg.inv(alpha)
    B = float(a[0])
    dB = float(np.sqrt(covariance[0, 0]))
    return B, dB


def theta_from_B(B):
    return (K3 / B) ** (1 / 3)
