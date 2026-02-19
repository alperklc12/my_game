from typing import List, Tuple, Union

EPSILON = 1e-9
Number = Union[int, float]
Matrix = List[List[float]]


def _abs(x: float) -> float:
    if x < 0.0:
        return -x
    return x


def is_close(a: float, b: float, tol: float = EPSILON) -> bool:
    diff = _abs(a - b)
    if diff <= tol:
        return True

    scale = _abs(a)
    b_abs = _abs(b)
    if b_abs > scale:
        scale = b_abs

    return diff <= tol * (1.0 + scale)


def generate_matrix(rows: int, cols: int, fill: Number = 0.0) -> Matrix:
    if rows < 0 or cols < 0:
        raise ValueError("Satır/sütun sayısı negatif olamaz.")

    out: Matrix = []
    fill_v = float(fill)
    for _ in range(rows):
        row: List[float] = []
        for _ in range(cols):
            row.append(fill_v)
        out.append(row)
    return out


def identity_matrix(n: int) -> Matrix:
    if n < 0:
        raise ValueError("Boyut negatif olamaz.")

    out = generate_matrix(n, n, 0.0)
    for i in range(n):
        out[i][i] = 1.0
    return out


def shape(m: Matrix) -> Tuple[int, int]:
    _validate_matrix(m, "m")
    rows = len(m)
    cols = 0
    if rows > 0:
        cols = len(m[0])
    return rows, cols


def _validate_matrix(m: Matrix, name: str = "matrix") -> None:
    if not isinstance(m, list):
        raise TypeError(f"{name} bir liste olmalı.")

    if len(m) == 0:
        return

    if not isinstance(m[0], list):
        raise ValueError(f"{name} satırlardan oluşmalı.")

    col_count = len(m[0])
    for i in range(len(m)):
        row = m[i]
        if not isinstance(row, list):
            raise ValueError(f"{name}[{i}] bir satır listesi olmalı.")
        if len(row) != col_count:
            raise ValueError(f"{name} düzensiz: satır uzunlukları farklı.")
        for j in range(len(row)):
            if not isinstance(row[j], (int, float)):
                raise TypeError(f"{name}[{i}][{j}] sayısal olmalı.")


def _same_shape(a: Matrix, b: Matrix) -> Tuple[int, int]:
    ar, ac = shape(a)
    br, bc = shape(b)
    if ar != br or ac != bc:
        raise ValueError(f"Boyut uyuşmazlığı: ({ar}, {ac}) != ({br}, {bc})")
    return ar, ac


def copy_matrix(m: Matrix) -> Matrix:
    r, c = shape(m)
    out = generate_matrix(r, c, 0.0)
    for i in range(r):
        for j in range(c):
            out[i][j] = float(m[i][j])
    return out


def transpose(m: Matrix) -> Matrix:
    r, c = shape(m)
    out = generate_matrix(c, r, 0.0)
    for i in range(r):
        for j in range(c):
            out[j][i] = float(m[i][j])
    return out


def add_matrices(a: Matrix, b: Matrix) -> Matrix:
    r, c = _same_shape(a, b)
    out = generate_matrix(r, c, 0.0)
    for i in range(r):
        for j in range(c):
            out[i][j] = float(a[i][j]) + float(b[i][j])
    return out


def sub_matrices(a: Matrix, b: Matrix) -> Matrix:
    r, c = _same_shape(a, b)
    out = generate_matrix(r, c, 0.0)
    for i in range(r):
        for j in range(c):
            out[i][j] = float(a[i][j]) - float(b[i][j])
    return out


def mul_s_matrix(m: Matrix, scalar: Number) -> Matrix:
    r, c = shape(m)
    s = float(scalar)
    out = generate_matrix(r, c, 0.0)
    for i in range(r):
        for j in range(c):
            out[i][j] = float(m[i][j]) * s
    return out


def div_s_matrix(m: Matrix, scalar: Number) -> Matrix:
    s = float(scalar)
    if is_close(s, 0.0):
        raise ZeroDivisionError("Skaler bölen sıfır olamaz.")
    return mul_s_matrix(m, 1.0 / s)


def matmul(a: Matrix, b: Matrix) -> Matrix:
    ar, ac = shape(a)
    br, bc = shape(b)
    if ac != br:
        raise ValueError(f"Matris çarpımı için uyuşmazlık: {ac} != {br}")

    out = generate_matrix(ar, bc, 0.0)
    for i in range(ar):
        for j in range(bc):
            total = 0.0
            for k in range(ac):
                total += float(a[i][k]) * float(b[k][j])
            out[i][j] = total
    return out


def trace(m: Matrix) -> float:
    r, c = shape(m)
    if r != c:
        raise ValueError("İz (trace) yalnızca kare matris için tanımlıdır.")

    total = 0.0
    for i in range(r):
        total += float(m[i][i])
    return total


def augment(a: Matrix, b: Matrix) -> Matrix:
    ar, ac = shape(a)
    br, bc = shape(b)
    if ar != br:
        raise ValueError("Augment için satır sayıları eşit olmalı.")

    out = generate_matrix(ar, ac + bc, 0.0)
    for i in range(ar):
        for j in range(ac):
            out[i][j] = float(a[i][j])
        for j in range(bc):
            out[i][ac + j] = float(b[i][j])
    return out


def _swap_rows(m: Matrix, i: int, j: int) -> None:
    if i == j:
        return
    temp = m[i]
    m[i] = m[j]
    m[j] = temp


def rref(m: Matrix) -> Matrix:
    out = copy_matrix(m)
    rows, cols = shape(out)

    pivot_row = 0
    for pivot_col in range(cols):
        if pivot_row >= rows:
            break

        # pivot bul
        best_row = -1
        best_val = 0.0
        for r in range(pivot_row, rows):
            v = _abs(float(out[r][pivot_col]))
            if v > best_val:
                best_val = v
                best_row = r

        if best_row == -1 or is_close(best_val, 0.0):
            continue

        _swap_rows(out, pivot_row, best_row)

        pivot = float(out[pivot_row][pivot_col])
        for c in range(cols):
            out[pivot_row][c] = float(out[pivot_row][c]) / pivot

        for r in range(rows):
            if r == pivot_row:
                continue
            factor = float(out[r][pivot_col])
            if is_close(factor, 0.0):
                continue
            for c in range(cols):
                out[r][c] = float(out[r][c]) - factor * float(out[pivot_row][c])

        pivot_row += 1

    for i in range(rows):
        for j in range(cols):
            if is_close(float(out[i][j]), 0.0):
                out[i][j] = 0.0
    return out


def determinant(m: Matrix) -> float:
    r, c = shape(m)
    if r != c:
        raise ValueError("Determinant yalnızca kare matris için tanımlıdır.")

    a = copy_matrix(m)
    n = r
    sign = 1.0

    for col in range(n):
        pivot = col
        best = _abs(float(a[col][col]))
        for row in range(col + 1, n):
            v = _abs(float(a[row][col]))
            if v > best:
                best = v
                pivot = row

        if is_close(best, 0.0):
            return 0.0

        if pivot != col:
            _swap_rows(a, pivot, col)
            sign = -sign

        pivot_val = float(a[col][col])
        for row in range(col + 1, n):
            factor = float(a[row][col]) / pivot_val
            for k in range(col, n):
                a[row][k] = float(a[row][k]) - factor * float(a[col][k])

    det = sign
    for i in range(n):
        det *= float(a[i][i])
    return det


def inverse(m: Matrix) -> Matrix:
    r, c = shape(m)
    if r != c:
        raise ValueError("Ters yalnızca kare matris için tanımlıdır.")

    n = r
    aug = augment(m, identity_matrix(n))
    red = rref(aug)

    for i in range(n):
        for j in range(n):
            target = 1.0 if i == j else 0.0
            if not is_close(float(red[i][j]), target, 1e-7):
                raise ValueError("Matris tekil; tersi yok.")

    out = generate_matrix(n, n, 0.0)
    for i in range(n):
        for j in range(n):
            out[i][j] = float(red[i][n + j])
    return out


def rank(m: Matrix) -> int:
    red = rref(m)
    rows, cols = shape(red)
    rk = 0
    for i in range(rows):
        non_zero = False
        for j in range(cols):
            if not is_close(float(red[i][j]), 0.0):
                non_zero = True
                break
        if non_zero:
            rk += 1
    return rk
