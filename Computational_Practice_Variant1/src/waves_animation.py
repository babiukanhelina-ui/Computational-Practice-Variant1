"""Variant 1 animation: two sinusoidal waves travelling in opposite directions."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'outputs'
OUT.mkdir(exist_ok=True)

A = 1.0
k = 2*np.pi/5
omega = 2*np.pi/4
x = np.linspace(0, 10, 700)

fig, ax = plt.subplots(figsize=(9,4.8))
line1, = ax.plot([], [], linewidth=2, label='Хвиля 1: A sin(kx − ωt) →')
line2, = ax.plot([], [], linewidth=2, label='Хвиля 2: A sin(kx + ωt) ←')
ax.set_xlim(0,10); ax.set_ylim(-2.2,2.2)
ax.set_xlabel('x'); ax.set_ylabel('Амплітуда')
ax.set_title('Дві хвилі рухаються у протилежних напрямках')
ax.grid(True, alpha=.3); ax.legend(loc='upper right')

def update(frame):
    t = frame/20
    y1 = A*np.sin(k*x - omega*t)
    y2 = A*np.sin(k*x + omega*t)
    line1.set_data(x,y1); line2.set_data(x,y2)
    return line1,line2

anim = FuncAnimation(fig, update, frames=100, interval=50, blit=True)
anim.save(OUT/'task4_opposite_waves.gif', writer=PillowWriter(fps=20))
plt.close(fig)
print(OUT/'task4_opposite_waves.gif')
