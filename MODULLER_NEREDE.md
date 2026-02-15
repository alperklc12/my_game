# Modüller Nerede? Nasıl Erişirim?

Bu repoda modüller proje kökünde ve `modules/` klasöründedir.

## 1) Dosya Konumları

- `vector_refactor.py` → Vektör işlemleri
- `matrix_refactor.py` → Matris işlemleri
- `modules/gauss_module.py` → Gauss eliminasyonu + Gauss-Jordan
- `modules/vector_module.py` → `vector_refactor` fonksiyonlarına kolay erişim
- `modules/matrix_module.py` → `matrix_refactor` fonksiyonlarına kolay erişim
- `all_modules.py` → Hepsini tek import ile kullanmak için giriş noktası

## 2) Hızlı Import Örnekleri

### Ayrı ayrı

```python
from modules import vector_module as vm
from modules import matrix_module as mm
from modules import gauss_module as gm
```

### Tek dosyadan

```python
import all_modules as m

v = [[3.0], [4.0]]
a = [[2.0, 1.0], [5.0, 3.0]]
b = [[1.0], [2.0]]

print(m.vector.norm(v))
print(m.matrix.determinant(a))
print(m.gauss.solve_gauss(a, b))
```

## 3) Çalıştırma Klasörü

Komutları repo kökünde çalıştır:

```bash
cd /workspace/my_game
python -c "import all_modules; print('ok')"
```

Eğer farklı klasörden çalışırsan Python import yolu repo kökünü görmeyebilir.
