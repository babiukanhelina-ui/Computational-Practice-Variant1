"""Short non-GUI demonstration of all five required geometric transforms."""
from geometry_gui import TransformableSpiral

spiral = TransformableSpiral(a=0.25, phi_max=6.283185307)
scaled_by_area = spiral ** (spiral.enclosed_area * 1.5)
fit_square = spiral / 10.0
scaled_at_point = spiral @ (0.0, 0.0, 1.25)
reflected = spiral ^ ((-1.0, 0.0), (1.0, 1.0))
rotated = spiral % 45.0

for name, obj in [
    ('scale to area', scaled_by_area),
    ('fit square', fit_square),
    ('scale at point', scaled_at_point),
    ('reflect line', reflected),
    ('rotate 45 degrees', rotated),
]:
    print(f'{name}: center={obj.center}, bounds={obj.bounds}, area≈{obj.enclosed_area:.6f}')
