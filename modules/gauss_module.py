"""Gauss eliminasyonu ve Gauss-Jordan için ayrı modül.

Bu modül, matris_refactor fonksiyonlarını kullanarak Ax=b sistemlerini çözer.
"""

from typing import List

import matrix_refactor as mm

Matrix = List[List[float]]


def _validate_system(a: Matrix, b: Matrix) -> None:
    ar, ac = mm.shape(a)
    br, bc = mm.shape(b)

    if ar != ac:
        raise ValueError("A matrisi kare olmalıdır.")
    if br != ar:
        raise ValueError("A ile b satır sayıları eşleşmelidir.")
    if bc != 1:
        raise ValueError("b vektörü n x 1 formatında olmalıdır.")


def gaussian_elimination(a: Matrix, b: Matrix) -> Matrix:
    """[A|b] üzerinde ileri eliminasyon yapıp üst üçgensel augmented matris döndürür."""
    _validate_system(a, b)
    n, _ = mm.shape(a)

    aug = mm.augment(mm.copy_matrix(a), mm.copy_matrix(b))

    for col in range(n):
        pivot = col
        best = 0.0
        for row in range(col, n):
            val = aug[row][col]
            if val < 0.0:
                val = -val
            if val > best:
                best = val
                pivot = row

        if mm.is_close(best, 0.0):
            raise ValueError("Tekil sistem: pivot 0.")

        if pivot != col:
            temp = aug[col]
            aug[col] = aug[pivot]
            aug[pivot] = temp

        pivot_val = float(aug[col][col])
        for row in range(col + 1, n):
            factor = float(aug[row][col]) / pivot_val
            if mm.is_close(factor, 0.0):
                continue
            for j in range(col, n + 1):
                aug[row][j] = float(aug[row][j]) - factor * float(aug[col][j])

    return aug


def back_substitution(upper_aug: Matrix) -> Matrix:
    """Üst üçgensel [U|c] matristen geri yerine koyma ile çözüm döndürür."""
    rows, cols = mm.shape(upper_aug)
    n = rows
    if cols != n + 1:
        raise ValueError("Augmented matris boyutu hatalı.")

    x = [[0.0] for _ in range(n)]
    for i in range(n - 1, -1, -1):
        rhs = float(upper_aug[i][n])
        for j in range(i + 1, n):
            rhs -= float(upper_aug[i][j]) * float(x[j][0])

        piv = float(upper_aug[i][i])
        if mm.is_close(piv, 0.0):
            raise ValueError("Tekil sistem: geri yerine koymada pivot 0.")
        x[i][0] = rhs / piv

    return x


def solve_gauss(a: Matrix, b: Matrix) -> Matrix:
    upper = gaussian_elimination(a, b)
    return back_substitution(upper)


def gauss_jordan_elimination(a: Matrix, b: Matrix) -> Matrix:
    """[A|b] üzerinde Gauss-Jordan yapıp [I|x] formu döndürür."""
    _validate_system(a, b)
    n, _ = mm.shape(a)
    aug = mm.augment(mm.copy_matrix(a), mm.copy_matrix(b))

    pivot_row = 0
    for pivot_col in range(n):
        pivot = -1
        best = 0.0
        for r in range(pivot_row, n):
            val = aug[r][pivot_col]
            if val < 0.0:
                val = -val
            if val > best:
                best = val
                pivot = r

        if pivot == -1 or mm.is_close(best, 0.0):
            raise ValueError("Tekil sistem: Gauss-Jordan pivot bulunamadı.")

        if pivot != pivot_row:
            temp = aug[pivot_row]
            aug[pivot_row] = aug[pivot]
            aug[pivot] = temp

        piv = float(aug[pivot_row][pivot_col])
        for c in range(n + 1):
            aug[pivot_row][c] = float(aug[pivot_row][c]) / piv

        for r in range(n):
            if r == pivot_row:
                continue
            factor = float(aug[r][pivot_col])
            if mm.is_close(factor, 0.0):
                continue
            for c in range(n + 1):
                aug[r][c] = float(aug[r][c]) - factor * float(aug[pivot_row][c])

        pivot_row += 1

    return aug


def solve_gauss_jordan(a: Matrix, b: Matrix) -> Matrix:
    rref_aug = gauss_jordan_elimination(a, b)
    n, cols = mm.shape(rref_aug)
    if cols != n + 1:
        raise ValueError("Gauss-Jordan sonucu boyut hatası.")

    x = [[0.0] for _ in range(n)]
    for i in range(n):
        x[i][0] = float(rref_aug[i][n])
    return x


__all__ = [
    "gaussian_elimination",
    "back_substitution",
    "solve_gauss",
    "gauss_jordan_elimination",
    "solve_gauss_jordan",
]
