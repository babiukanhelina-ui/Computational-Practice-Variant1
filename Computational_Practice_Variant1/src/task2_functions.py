import numpy as np

x = np.array([1, 5, 7], dtype=float)

y1 = 1 / (np.power(x, 2/3) + np.power(x, 5/6))
y2 = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
y3 = 0.5 * np.arctan(x**2)

print("RESULTS OF FUNCTION CALCULATIONS")
print("-" * 55)
print(f"{'x':<10}{'y1':<15}{'y2':<15}{'y3':<15}")
print("-" * 55)

for i in range(len(x)):
    print(f"{x[i]:<10.0f}{y1[i]:<15.6f}{y2[i]:<15.6f}{y3[i]:<15.6f}")

print("-" * 55)
print("Calculations completed successfully.")
