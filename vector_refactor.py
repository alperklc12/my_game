from typing import List, Tuple, Union

EPSILON = 1e-9
PI = 3.141592653589793
TWO_PI = 6.283185307179586
HALF_PI = 1.5707963267948966

Vector = List[List[float]]
Number = Union[float, int]


def _abs(x: float) -> float:
    if x < 0.0:
        return -x
    return x


def is_close(a: float, b: float, tol: float = EPSILON) -> bool:
    """Absolute + relative tolerance check (math.isclose benzeri)."""
    diff = _abs(a - b)
    if diff <= tol:
        return True

    scale = _abs(a)
    b_abs = _abs(b)
    if b_abs > scale:
        scale = b_abs

    return diff <= tol * (1.0 + scale)


def clamp(a: float, min_v: float, max_v: float) -> float:
    if min_v > max_v:
        raise ValueError("min_v, max_v'den büyük olamaz.")
    if a < min_v:
        return min_v
    if a > max_v:
        return max_v
    return a


def generate_vector(n: int) -> Vector:
    if n < 0:
        raise ValueError("Vektör boyutu negatif olamaz.")
    return [[0.0] for _ in range(n)]


def _validate_vector(v: Vector, name: str = "vector") -> None:
    if not isinstance(v, list):
        raise TypeError(f"{name} bir liste olmalı.")

    for i in range(len(v)):
        row = v[i]
        if not isinstance(row, list) or len(row) != 1:
            raise ValueError(f"{name}[{i}] elemanı [x] formatında olmalı.")
        value = row[0]
        if not isinstance(value, (int, float)):
            raise TypeError(f"{name}[{i}][0] sayısal olmalı.")


def get_dim_vector(v: Vector) -> int:
    _validate_vector(v, "v")
    return len(v)


def _validate_same_dim(v: Vector, u: Vector) -> int:
    n = get_dim_vector(v)
    m = get_dim_vector(u)
    if n != m:
        raise ValueError(f"Boyut uyuşmazlığı: {n} != {m}")
    return n


def add_vectors(v: Vector, u: Vector) -> Vector:
    n = _validate_same_dim(v, u)
    out = generate_vector(n)
    for i in range(n):
        out[i][0] = float(v[i][0]) + float(u[i][0])
    return out


def sub_vectors(v: Vector, u: Vector) -> Vector:
    n = _validate_same_dim(v, u)
    out = generate_vector(n)
    for i in range(n):
        out[i][0] = float(v[i][0]) - float(u[i][0])
    return out


def mul_s_vector(v: Vector, a: Number) -> Vector:
    n = get_dim_vector(v)
    out = generate_vector(n)
    a_f = float(a)
    for i in range(n):
        out[i][0] = float(v[i][0]) * a_f
    return out


def div_s_vector(v: Vector, a: Number) -> Vector:
    a_f = float(a)
    if is_close(a_f, 0.0):
        raise ZeroDivisionError("Skaler bölen sıfır olamaz.")
    n = get_dim_vector(v)
    out = generate_vector(n)
    for i in range(n):
        out[i][0] = float(v[i][0]) / a_f
    return out


def dot_product(v: Vector, u: Vector) -> float:
    n = _validate_same_dim(v, u)
    total = 0.0
    for i in range(n):
        total += float(v[i][0]) * float(u[i][0])
    return total


def sqrt_newton(x: float, max_iter: int = 50) -> float:
    if x < 0.0:
        raise ValueError("Negatif sayının reel karekökü yoktur.")
    if is_close(x, 0.0):
        return 0.0

    guess = x
    if x < 1.0:
        guess = 1.0

    for _ in range(max_iter):
        prev = guess
        guess = 0.5 * (guess + (x / guess))
        if is_close(prev, guess, 1e-12):
            break
    return guess


def norm(v: Vector) -> float:
    n = get_dim_vector(v)
    total = 0.0
    for i in range(n):
        val = float(v[i][0])
        total += val * val
    return sqrt_newton(total)


def normalize(v: Vector) -> Vector:
    nrm = norm(v)
    if is_close(nrm, 0.0):
        raise ZeroDivisionError("Sıfır vektör normalize edilemez.")
    return div_s_vector(v, nrm)


def _range_reduce_radians(x: float) -> float:
    while x > PI:
        x -= TWO_PI
    while x < -PI:
        x += TWO_PI
    return x


def cos_series(x: float, terms: int = 12) -> float:
    """Maclaurin serisiyle cos(x) yaklaşımı."""
    if terms < 1:
        raise ValueError("terms en az 1 olmalı.")

    x = _range_reduce_radians(x)
    term = 1.0
    total = 1.0
    k = 1
    while k < terms:
        # term_k = term_(k-1) * ( -x^2 / ((2k-1)(2k)) )
        denom = float((2 * k - 1) * (2 * k))
        term = term * (-x * x / denom)
        total += term
        k += 1
    return total


def sin_series(x: float, terms: int = 12) -> float:
    """Maclaurin serisiyle sin(x) yaklaşımı."""
    if terms < 1:
        raise ValueError("terms en az 1 olmalı.")

    x = _range_reduce_radians(x)
    term = x
    total = x
    k = 1
    while k < terms:
        # term_k = term_(k-1) * ( -x^2 / ((2k)(2k+1)) )
        denom = float((2 * k) * (2 * k + 1))
        term = term * (-x * x / denom)
        total += term
        k += 1
    return total


def acos_newton(x: float, max_iter: int = 25) -> float:
    """arccos(x) için Newton yöntemi; cos/sin serileri kullanılır."""
    x = clamp(x, -1.0, 1.0)

    if is_close(x, 1.0):
        return 0.0
    if is_close(x, -1.0):
        return PI

    # Başlangıç tahmini: orta bölgeden başla
    y = HALF_PI - x
    y = clamp(y, 0.0, PI)

    for _ in range(max_iter):
        c = cos_series(y, 14)
        s = sin_series(y, 14)

        if is_close(s, 0.0, 1e-12):
            break

        # f(y)=cos(y)-x, f'(y)=-sin(y)
        delta = (c - x) / (-s)
        y = y - delta
        y = clamp(y, 0.0, PI)

        if is_close(delta, 0.0, 1e-12):
            break

    return y


def angle(v: Vector, u: Vector) -> float:
    nv = norm(v)
    nu = norm(u)
    if is_close(nv, 0.0) or is_close(nu, 0.0):
        raise ZeroDivisionError("Sıfır vektör ile açı hesaplanamaz.")

    costheta = dot_product(v, u) / (nv * nu)
    costheta = clamp(costheta, -1.0, 1.0)
    return acos_newton(costheta)


def project_v_to_u(v: Vector, u: Vector) -> Tuple[float, Vector]:
    _validate_same_dim(v, u)
    sq_u = dot_product(u, u)
    if is_close(sq_u, 0.0):
        raise ValueError("Sıfır vektörü üzerine izdüşüm alınamaz.")

    ratio = dot_product(v, u) / sq_u
    return ratio, mul_s_vector(u, ratio)
