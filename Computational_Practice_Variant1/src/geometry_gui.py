"""GUI for the first variant: Archimedean spiral and five geometric transforms."""
from __future__ import annotations
import math
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class GeometryObject:
    """Base 2-D object represented by an ordered collection of points."""
    def __init__(self, points: np.ndarray):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError('Потрібно передати масив щонайменше з трьох 2D-точок.')
        self.points = points.copy()

    @property
    def center(self) -> np.ndarray:
        """Geometric center approximated by the centroid of sampled points."""
        return self.points.mean(axis=0)

    @property
    def bounds(self):
        return self.points.min(axis=0), self.points.max(axis=0)

    @property
    def width_height(self):
        lo, hi = self.bounds
        return hi - lo

    @property
    def enclosed_area(self) -> float:
        """Shoelace area after closing the sampled curve with a straight segment."""
        x, y = self.points[:, 0], self.points[:, 1]
        return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)

    def _from_points(self, points: np.ndarray):
        obj = self.__class__.__new__(self.__class__)
        obj.__dict__ = self.__dict__.copy()
        obj.points = np.asarray(points, dtype=float).copy()
        return obj


class ArchimedeanSpiral(GeometryObject):
    """r=a*phi, converted into Cartesian coordinates."""
    def __init__(self, a: float = 0.25, phi_max: float = 6 * math.pi, samples: int = 1200):
        if a <= 0 or phi_max <= 0 or samples < 20:
            raise ValueError('a та φmax мають бути додатними, samples >= 20.')
        self.a = float(a)
        self.phi_max = float(phi_max)
        self.samples = int(samples)
        self.phi = np.linspace(0.0, self.phi_max, self.samples)
        r = self.a * self.phi
        x = r * np.cos(self.phi)
        y = r * np.sin(self.phi)
        super().__init__(np.column_stack((x, y)))


class TransformableSpiral(ArchimedeanSpiral):
    """Spiral extended by five affine transformations and operator overloads.

    Operators used to pass transformation parameters:
      curve ** area       - scale about geometric centre to target enclosed area;
      curve / side        - fit in a square of the specified side length;
      curve * factor      - uniform scale about geometric centre;
      curve @ (cx,cy,k)   - scale about the selected point by factor k;
      curve ^ ((p1),(p2))- reflect across the line through p1 and p2;
      curve % angle_deg   - rotate about geometric centre by angle in degrees.
    """
    def _scale_about(self, center: np.ndarray, factor: float):
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError('Коефіцієнт масштабування має бути додатним.')
        return self._from_points(center + factor * (self.points - center))

    def scale_to_area(self, target_area: float):
        if target_area <= 0 or self.enclosed_area <= 0:
            raise ValueError('Площа має бути додатною.')
        factor = math.sqrt(target_area / self.enclosed_area)
        return self._scale_about(self.center, factor)

    def fit_square(self, side: float):
        if side <= 0:
            raise ValueError('Сторона квадрата має бути додатною.')
        wh = self.width_height
        largest = float(max(wh))
        if largest == 0:
            raise ValueError('Неможливо масштабувати вироджену фігуру.')
        return self._scale_about(self.center, side / largest)

    def scale_at_point(self, cx: float, cy: float, factor: float):
        return self._scale_about(np.array([cx, cy], dtype=float), factor)

    def reflect_line(self, p1, p2):
        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        direction = p2 - p1
        norm2 = float(direction @ direction)
        if norm2 == 0:
            raise ValueError('Точки прямої мають бути різними.')
        projection = p1 + np.outer((self.points - p1) @ direction / norm2, direction)
        return self._from_points(2 * projection - self.points)

    def rotate(self, angle_deg: float):
        angle = math.radians(angle_deg)
        c = self.center
        rot = np.array([[math.cos(angle), -math.sin(angle)],
                        [math.sin(angle), math.cos(angle)]])
        return self._from_points((self.points - c) @ rot.T + c)

    def __mul__(self, factor):
        return self._scale_about(self.center, float(factor))

    def __pow__(self, target_area):
        return self.scale_to_area(float(target_area))

    def __truediv__(self, side):
        return self.fit_square(float(side))

    def __matmul__(self, params):
        cx, cy, factor = params
        return self.scale_at_point(float(cx), float(cy), float(factor))

    def __xor__(self, line):
        p1, p2 = line
        return self.reflect_line(p1, p2)

    def __mod__(self, angle_deg):
        return self.rotate(float(angle_deg))


class SpiralApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Обчислювальна практика — варіант 1: спіраль Архімеда')
        self.geometry('1000x720')
        self.minsize(780, 560)
        self.original = TransformableSpiral()
        self.current = self.original
        self._build_menu()
        self._build_ui()
        self._draw()

    def _build_menu(self):
        bar = tk.Menu(self)
        file_menu = tk.Menu(bar, tearoff=False)
        file_menu.add_command(label='Побудувати', command=self._rebuild)
        file_menu.add_command(label='Скинути перетворення', command=self._reset)
        file_menu.add_separator()
        file_menu.add_command(label='Вихід', command=self.destroy)
        bar.add_cascade(label='Файл', menu=file_menu)
        trans = tk.Menu(bar, tearoff=False)
        trans.add_command(label='1. Масштабування за площею', command=self._area)
        trans.add_command(label='2. Вписати у квадрат', command=self._square)
        trans.add_command(label='3. Масштабування від вибраної точки', command=self._point_scale)
        trans.add_command(label='4. Віддзеркалення відносно прямої', command=self._reflection)
        trans.add_command(label='5. Поворот відносно центру', command=self._rotation)
        bar.add_cascade(label='Перетворення', menu=trans)
        help_menu = tk.Menu(bar, tearoff=False)
        help_menu.add_command(label='Про програму', command=lambda: messagebox.showinfo(
            'Про програму', 'Графічний GUI для спіралі Архімеда r=aφ. Реалізовано п’ять афінних перетворень.'))
        bar.add_cascade(label='Довідка', menu=help_menu)
        self.config(menu=bar)

    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill='x')
        ttk.Label(top, text='Параметр a:').pack(side='left')
        self.a_var = tk.StringVar(value='0.25')
        ttk.Entry(top, textvariable=self.a_var, width=9).pack(side='left', padx=(4,14))
        ttk.Label(top, text='Максимальний кут φ (радіани):').pack(side='left')
        self.phi_var = tk.StringVar(value=f'{6*math.pi:.6f}')
        ttk.Entry(top, textvariable=self.phi_var, width=12).pack(side='left', padx=4)
        ttk.Button(top, text='Побудувати', command=self._rebuild).pack(side='left', padx=8)
        ttk.Button(top, text='Скинути', command=self._reset).pack(side='left')
        self.status = tk.StringVar(value='r = aφ; x = r cosφ; y = r sinφ')
        ttk.Label(self, textvariable=self.status, padding=(10,0,10,8)).pack(fill='x')
        fig = Figure(figsize=(8,5), dpi=100)
        self.ax = fig.add_subplot(111)
        self.fig_canvas = FigureCanvasTkAgg(fig, master=self)
        self.fig_canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)
        bottom = ttk.Frame(self, padding=8)
        bottom.pack(fill='x')
        for label, cmd in [
            ('За площею', self._area), ('У квадрат', self._square),
            ('Від точки', self._point_scale), ('Віддзеркалити', self._reflection),
            ('Повернути', self._rotation)]:
            ttk.Button(bottom, text=label, command=cmd).pack(side='left', padx=4)

    def _draw(self):
        self.ax.clear()
        self.ax.plot(self.original.points[:,0], self.original.points[:,1], '--',
                     color='gray', linewidth=1, label='Початкова спіраль')
        self.ax.plot(self.current.points[:,0], self.current.points[:,1],
                     color='#1769aa', linewidth=2, label='Поточний об’єкт')
        self.ax.scatter(*self.current.center, color='crimson', s=25, label='Геометричний центр')
        self.ax.set_aspect('equal', adjustable='datalim')
        self.ax.grid(True, alpha=.3)
        self.ax.set_xlabel('x'); self.ax.set_ylabel('y')
        self.ax.legend(loc='best')
        self.fig_canvas.draw_idle()

    def _rebuild(self):
        try:
            obj = TransformableSpiral(float(self.a_var.get()), float(self.phi_var.get()))
            self.original = self.current = obj
            self.status.set(f'Побудовано r=aφ, a={obj.a:g}, φmax={obj.phi_max:g}')
            self._draw()
        except Exception as exc:
            messagebox.showerror('Помилка параметрів', str(exc))

    def _reset(self):
        self.current = self.original
        self.status.set('Перетворення скинуто.')
        self._draw()

    def _apply(self, operation, label):
        try:
            self.current = operation()
            self.status.set(label)
            self._draw()
        except Exception as exc:
            messagebox.showerror('Помилка перетворення', str(exc))

    def _area(self):
        area = simpledialog.askfloat('Масштабування за площею', 'Введіть бажану площу:', minvalue=1e-9)
        if area is not None: self._apply(lambda: self.current ** area, f'Площа після масштабування ≈ {area:g}')

    def _square(self):
        side = simpledialog.askfloat('Вписати у квадрат', 'Введіть довжину сторони квадрата:', minvalue=1e-9)
        if side is not None: self._apply(lambda: self.current / side, f'Об’єкт вписано у квадрат зі стороною {side:g}')

    def _point_scale(self):
        cx = simpledialog.askfloat('Масштабування від точки', 'Координата cx:')
        if cx is None: return
        cy = simpledialog.askfloat('Масштабування від точки', 'Координата cy:')
        if cy is None: return
        k = simpledialog.askfloat('Масштабування від точки', 'Коефіцієнт k:', minvalue=1e-9)
        if k is not None: self._apply(lambda: self.current @ (cx,cy,k), f'Масштабування від точки ({cx:g}; {cy:g}), k={k:g}')

    def _reflection(self):
        values=[]
        for name in ['x1','y1','x2','y2']:
            val=simpledialog.askfloat('Віддзеркалення', f'Введіть {name}:')
            if val is None: return
            values.append(val)
        p1=(values[0],values[1]); p2=(values[2],values[3])
        self._apply(lambda: self.current ^ (p1,p2), f'Віддзеркалення відносно прямої через {p1} та {p2}')

    def _rotation(self):
        angle=simpledialog.askfloat('Поворот', 'Кут повороту у градусах:')
        if angle is not None: self._apply(lambda: self.current % angle, f'Поворот на {angle:g}° відносно геометричного центру')


if __name__ == '__main__':
    SpiralApp().mainloop()
