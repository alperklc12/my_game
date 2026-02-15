"""Tek dosyadan erişim: vektör, matris ve Gauss modülleri.

Kullanım:
    import all_modules as m
    v = m.vector.generate_vector(3)
"""

from modules import vector_module as vector
from modules import matrix_module as matrix
from modules import gauss_module as gauss

__all__ = ["vector", "matrix", "gauss"]
