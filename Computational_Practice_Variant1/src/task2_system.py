import numpy as np
import sympy as sp
from scipy.optimize import root_scalar

# Заміна t = sqrt(y)
t = sp.symbols("t")

# Рівняння п'ятого степеня
polynomial = 9*t**5 - 9*t**4 - 6*t**3 + 6*t**2 + t - 3

print("SOLUTION OF THE SYSTEM OF EQUATIONS")
print("=" * 55)

# Знаходження коренів
roots = sp.nroots(polynomial)

print("\nAll polynomial roots:")
for r in roots:
    print(r)

# Чисельне знаходження допустимого кореня
f = sp.lambdify(t, polynomial, "numpy")
result = root_scalar(f, bracket=[1.0, 1.5], method="brentq")

t_value = result.root

# Обчислення x та y
y = t_value**2
x = 2 / (1 - 3*t_value**2)

# Перевірка системи
eq1 = 2/x + 3*y
eq2 = -x**2 + 2*np.sqrt(y)

print("\nACCEPTABLE SOLUTION:")
print(f"t = {t_value:.6f}")
print(f"x = {x:.6f}")
print(f"y = {y:.6f}")

print("\nCHECK OF THE ORIGINAL EQUATIONS:")
print(f"First equation: {eq1:.6f}")
print(f"Second equation: {eq2:.6f}")

print("\nCHECK OF CONDITIONS:")
print(f"x != 0: {x != 0}")
print(f"y >= 0: {y >= 0}")

print("\nThe solution has been found and verified.")
