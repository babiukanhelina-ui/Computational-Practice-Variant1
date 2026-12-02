from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, curve_fit
from scipy.interpolate import CubicSpline, UnivariateSpline
from scipy.signal import savgol_filter

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs'
FIG = BASE / 'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

plt.rcParams.update({'figure.figsize': (8, 5), 'axes.grid': True, 'font.size': 10})

results = {}

# ---------------- Practical assignment 1 ----------------
# 1. Values of the three functions for x = 1, 5, 7.
x = np.array([1.0, 5.0, 7.0])
f1 = 1.0 / (np.cbrt(x**2) + np.power(x, 5.0/6.0))
f2 = np.exp(-(x**2)/2.0) / np.sqrt(2.0*np.pi)
f3 = 0.5 * np.arctan(x**2)
results['PA1_1'] = {
    'x': x.tolist(), 'f1': f1.tolist(), 'f2': f2.tolist(), 'f3': f3.tolist(),
    'f1_formula': '1 / (cuberoot(x^2) + sixthroot(x^5))',
    'f2_formula': 'exp(-x^2/2) / sqrt(2*pi)',
    'f3_formula': '0.5 * arctan(x^2)'
}

# 2. Linear system.
A = np.array([[1, -2, 1], [2, 1, -3], [-1, 1, 5]], dtype=float)
b = np.array([0, 1, 1], dtype=float)
sol_linear = np.linalg.solve(A, b)
results['PA1_2'] = {'A': A.tolist(), 'b': b.tolist(), 'solution': sol_linear.tolist(), 'det_A': float(np.linalg.det(A))}

# 3. f(x) = sin(x) + cos(x) - 1.
xx = np.linspace(-2*np.pi, 2*np.pi, 800)
ff = np.sin(xx) + np.cos(xx) - 1
fig, ax = plt.subplots()
ax.plot(xx, ff, label='f(x) = sin(x) + cos(x) - 1')
ax.axhline(0, linewidth=0.8)
ax.set(title='Практичне завдання 1.3', xlabel='x', ylabel='f(x)')
ax.legend(); fig.tight_layout(); fig.savefig(FIG/'pa1_03_function.png', dpi=160); plt.close(fig)
results['PA1_3'] = {'function': 'sin(x) + cos(x) - 1', 'plot': 'figures/pa1_03_function.png'}

# 4. Vector operations.
V1 = np.array([2.0, 3.0, 1.0])
V2 = np.array([4.0, 1.0, 7.0])
sinV1 = np.sin(V1)
results['PA1_4'] = {
    'V1_times_3': (V1*3).tolist(), 'V1_minus_V2': (V1-V2).tolist(),
    'dot_product': float(V1 @ V2), 'cross_product': np.cross(V1,V2).tolist(),
    'sum_V1': float(np.sum(V1)), 'transpose_V2': V2.reshape(1,-1).tolist(),
    'norm_V1': float(np.linalg.norm(V1)), 'sin_V1': sinV1.tolist(),
    'norm_sin_V1': float(np.linalg.norm(sinV1))
}

# 5. Example 2x3 matrix and transpose.
M = np.array([[1,2,3],[4,5,6]], dtype=float)
results['PA1_5'] = {'M': M.tolist(), 'transpose': M.T.tolist()}

# 6. Identity matrix and trace.
E = np.eye(5)
results['PA1_6'] = {'E_5x5': E.astype(int).tolist(), 'trace': float(np.trace(E))}

# 7-9. Chosen example matrices (the methodical guide allows any 3x3 matrices).
M1 = np.array([[1,2,3],[0,1,4],[5,6,0]], dtype=float)
M2 = np.array([[2,0,1],[1,3,0],[4,2,1]], dtype=float)
P = M1 @ M2
MM = M1 + M2
expMM = np.exp(MM)  # element-wise exponential, as in matrix-wise scalar function evaluation.
combined = np.column_stack((MM, V1))
rows_sorted = combined[np.argsort(combined[:,0])]
cols_sorted = combined[:,np.argsort(combined[0,:])]
results['PA1_7'] = {
    'M1': M1.tolist(), 'M2': M2.tolist(), 'product': P.tolist(),
    'det_product': float(np.linalg.det(P)), 'second_column': P[:,1].tolist(),
    'third_row': P[2,:].tolist()
}
results['PA1_8'] = {'MM': MM.tolist(), 'elementwise_exp_MM': expMM.tolist()}
results['PA1_9'] = {'MM_with_V1_as_last_column': combined.tolist(),
                    'rows_sorted_by_first_column': rows_sorted.tolist(),
                    'columns_sorted_by_first_row': cols_sorted.tolist()}

# 10. Eigenvalues and eigenvector for the second largest eigenvalue.
EIG = np.array([[4,1,0],[1,3,0],[0,0,2]], dtype=float)
eigvals, eigvecs = np.linalg.eig(EIG)
order = np.argsort(eigvals)[::-1]
eigvals_sorted = eigvals[order]
eigvec_second = eigvecs[:, order[1]]
results['PA1_10'] = {'matrix': EIG.tolist(), 'eigenvalues_descending': eigvals_sorted.real.tolist(),
                    'second_eigenvalue': float(eigvals_sorted[1].real),
                    'corresponding_eigenvector': eigvec_second.real.tolist()}

# 11. Range function + sampled integer index graph.
xr = np.arange(0.0, np.pi/2 + 1e-9, 0.1)
yr = xr * np.sin(2*xr)**2
idx = np.arange(0,16)
xi = idx/10.0
yi = xi * np.sin(2*xi)**2
fig, ax = plt.subplots()
ax.plot(xr, yr, label='x sin²(2x)')
ax.scatter(xi, yi, s=22, label='discrete points i/10')
ax.set(title='Практичне завдання 1.11', xlabel='x', ylabel='y'); ax.legend()
fig.tight_layout(); fig.savefig(FIG/'pa1_11_function.png', dpi=160); plt.close(fig)
results['PA1_11'] = {'range_x_0_to_pi_over_2_step_0_1': {'x': xr.tolist(), 'y': yr.tolist()},
                     'integer_index_0_to_15': {'i': idx.tolist(), 'x_i': xi.tolist(), 'y_i': yi.tolist()},
                     'plot': 'figures/pa1_11_function.png'}

# 12. Surface g(x,y)=x^2-y^2.
grid = np.linspace(-5,5,101)
X,Y = np.meshgrid(grid,grid)
Z = X**2 - Y**2
fig = plt.figure(figsize=(8,6)); ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X,Y,Z,cmap='viridis',edgecolor='none',alpha=0.92)
ax.set(title='Практичне завдання 1.12: g(x,y)=x²-y²', xlabel='x', ylabel='y', zlabel='g(x,y)')
fig.tight_layout(); fig.savefig(FIG/'pa1_12_surface.png', dpi=160); plt.close(fig)
results['PA1_12'] = {'function': 'x^2-y^2', 'x_range': [-5,5], 'y_range': [-5,5], 'plot': 'figures/pa1_12_surface.png'}

# 13. Sphere. The source has y=R*sin(phi)*cos(theta), which is inconsistent with a sphere.
# Use standard spherical parametrization y=R*sin(phi)*sin(theta) so x^2+y^2+z^2=R^2.
R = 8.0
phi = np.linspace(0,2*np.pi,30)
theta = np.linspace(0,np.pi,30)
PHI,THETA = np.meshgrid(phi,theta)
XS = R*np.cos(PHI)*np.sin(THETA)
YS = R*np.sin(PHI)*np.sin(THETA)
ZS = R*np.cos(THETA)
fig = plt.figure(figsize=(7,6)); ax=fig.add_subplot(111,projection='3d')
ax.plot_surface(XS,YS,ZS,cmap='coolwarm',edgecolor='none',alpha=0.9)
ax.set_box_aspect((1,1,1)); ax.set(title='Практичне завдання 1.13: сфера R=8',xlabel='x',ylabel='y',zlabel='z')
fig.tight_layout(); fig.savefig(FIG/'pa1_13_sphere.png',dpi=160); plt.close(fig)
results['PA1_13'] = {'R':8,'N':30,'parametrization_used':'x=R*cos(phi)*sin(theta); y=R*sin(phi)*sin(theta); z=R*cos(theta)',
                     'note':'У методичці в надрукованій формулі для y стоїть cos(theta); це не дає сферу. Для коректної сфери використано sin(theta).',
                     'plot':'figures/pa1_13_sphere.png'}

# 14. Animated sphere with R(f)=abs(cos(f)), 20 frames, 3 fps.
fig = plt.figure(figsize=(6,5)); ax=fig.add_subplot(111,projection='3d')
frames=20
phis=np.linspace(0,2*np.pi,30); thetas=np.linspace(0,np.pi,30)
PH,TH=np.meshgrid(phis,thetas)
def update_sphere(k):
    ax.clear()
    f=2*np.pi*k/frames
    rr=abs(np.cos(f))
    xx=rr*np.cos(PH)*np.sin(TH); yy=rr*np.sin(PH)*np.sin(TH); zz=rr*np.cos(TH)
    ax.plot_surface(xx,yy,zz,cmap='plasma',edgecolor='none',alpha=.92)
    lim=1.05
    ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_zlim(-lim,lim)
    ax.set_box_aspect((1,1,1)); ax.set_title(f'R(f)=|cos(f)|, кадр {k+1}/{frames}')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    return []
anim=FuncAnimation(fig, update_sphere, frames=frames, interval=1000/3, blit=False)
anim.save(OUT/'pa1_14_variable_sphere.gif', writer=PillowWriter(fps=3))
plt.close(fig)
results['PA1_14']={'frames':20,'fps':3,'radius':'abs(cos(f))','animation':'outputs/pa1_14_variable_sphere.gif'}

# 15. Polar functions with N=15, phi from 0 to 2*pi at step 1/N.
N=15
ph=np.arange(0,2*np.pi+1e-12,1/N)
r_a=1+np.sin(2*ph+3*np.pi/2)
r_b=1+np.sin(3*ph+np.pi)/2
fig=plt.figure(figsize=(8,5)); ax=fig.add_subplot(111,projection='polar')
ax.plot(ph,r_a,label='r(φ)=1+sin(2φ+3π/2)')
ax.plot(ph,r_b,label='r₁(φ)=1+sin(3φ+π)/2')
ax.set_title('Практичне завдання 1.15'); ax.legend(loc='upper right',bbox_to_anchor=(1.3,1.15))
fig.tight_layout(); fig.savefig(FIG/'pa1_15_polar.png',dpi=160); plt.close(fig)
results['PA1_15']={'N':15,'phi_step':1/15,'phi_end':float(ph[-1]),'plot':'figures/pa1_15_polar.png'}

# 16. Spatial curve.
N=40
i=np.arange(1,N+1)
xc=np.cos(3*np.pi*i/N); yc=np.sin(3*np.pi*i/N); sc=3*i/N
fig=plt.figure(figsize=(8,6)); ax=fig.add_subplot(111,projection='3d')
ax.plot(xc,yc,sc,'o-',markersize=2)
ax.set(title='Практичне завдання 1.16: просторова крива',xlabel='xᵢ',ylabel='yᵢ',zlabel='sᵢ')
fig.tight_layout(); fig.savefig(FIG/'pa1_16_spatial_curve.png',dpi=160); plt.close(fig)
results['PA1_16']={'N':40,'first_point':[float(xc[0]),float(yc[0]),float(sc[0])],
                   'last_point':[float(xc[-1]),float(yc[-1]),float(sc[-1])],
                   'note':'Для повторного експерименту достатньо встановити N=80 або більше.',
                   'plot':'figures/pa1_16_spatial_curve.png'}

# ---------------- Practical assignment 2 ----------------
# 1a: solve 2/x + 3y = 1; -x^2 + 2sqrt(y)=2. Set t=sqrt(y)>=1.
f_t=lambda t: 2.0/(1.0-3.0*t*t)+np.sqrt(2.0*t-2.0)
t=brentq(f_t,1.0000001,100)
x_a=-np.sqrt(2*t-2); y_a=t*t
# 1b: e^(x/2)=y and x^2-y+1=0 => e^(x/2)=x^2+1.
f_x=lambda q: np.exp(q/2.0)-q*q-1.0
x_b1=0.0; x_b2=brentq(f_x,0.5,1.0); x_b3=brentq(f_x,8.0,9.0)
results['PA2_1']={
 'system_a':{'equations':['2/x + 3y = 1','-x^2 + 2*sqrt(y) = 2'],'real_solution':{'x':float(x_a),'y':float(y_a)},
             'verification':[float(2/x_a+3*y_a),float(-x_a*x_a+2*np.sqrt(y_a))],
             'note':'Єдиний дійсний розв’язок: після t=sqrt(y)>=1 отримуємо строго зростаюче рівняння.'},
 'system_b':{'equations':['exp(x/2)-y = 0','x^2-y+1 = 0'],
             'real_solutions':[{'x':float(x_b1),'y':1.0},{'x':float(x_b2),'y':float(x_b2*x_b2+1)},{'x':float(x_b3),'y':float(x_b3*x_b3+1)}],
             'verification':[float(f_x(x_b1)),float(f_x(x_b2)),float(f_x(x_b3))]}}

# 2. y' = - exp(x)/(exp(x)+1), y(0)=0.5.
y3=0.5+np.log(2)-np.log(np.exp(3)+1)
results['PA2_2']={'solution':'y(x)=0.5+ln(2)-ln(exp(x)+1)', 'y_at_3':float(y3)}

# 3. y''' - y' = 0, y(0)=3, y'(0)=1, y''(0)=1.
results['PA2_3']={'solution':'y(x)=2+exp(x)', 'y_at_1':float(2+np.e), 'y_prime_at_1':float(np.e), 'y_second_at_1':float(np.e)}

# 4. Coupled second order system, exact eigenspace solution.
T=1.5
a=-np.cosh(T)+3*np.sinh(T); ap=-np.sinh(T)+3*np.cosh(T)
bfun=3*np.cos(T)-4*np.sin(T); bp=-3*np.sin(T)-4*np.cos(T)
xT=3*a+bfun; yT=a+bfun; xpT=3*ap+bp; ypT=ap+bp
results['PA2_4']={'solution':{'a(t)':'-cosh(t)+3*sinh(t)','b(t)':'3*cos(t)-4*sin(t)',
                              'x(t)':'3*a(t)+b(t)','y(t)':'a(t)+b(t)'},
                 'at_x_1_5':{'x':float(xT),'y':float(yT),'x_prime':float(xpT),'y_prime':float(ypT)}}

# 5. Boundary-value problem y''' + (1/2)y*y''=0, y(0)=y'(0)=0, y'(8)=1.
def shoot(s):
    def fun(t,z):
        yy,yp,ypp=z
        return [yp,ypp,-0.5*yy*ypp]
    sol=solve_ivp(fun,(0,8),(0,0,s),rtol=1e-10,atol=1e-12,max_step=0.01,dense_output=True)
    return sol.y[1,-1]-1.0,sol
s0=brentq(lambda s:shoot(s)[0],1e-4,10)
_,sol=shoot(s0)
results['PA2_5']={'initial_second_derivative_y2_0':float(s0),
                  'at_x_8':{'y':float(sol.y[0,-1]),'y_prime':float(sol.y[1,-1]),'y_second':float(sol.y[2,-1])},
                  'method':'shooting: adjust y\'\' (0) until y\'(8)=1'}

# 6. Roots of cubic polynomial.
roots=np.roots([2,20,-2,100])
results['PA2_6']={'polynomial':'2*x^3+20*x^2-2*x+100',
                  'roots':[{'real':float(q.real),'imag':float(q.imag)} for q in roots]}

# 7. Interpolation and regression on point set.
px=np.array([0.1,5,1.1,0.5,3.4,2.7,1.9,4,4.7],float)
py=np.array([10,1.3,5,7,3,4.5,6,2.5,1.5],float)
order=np.argsort(px); pxx=px[order]; pyy=py[order]
cs=CubicSpline(pxx,pyy)
coef_lin=np.polyfit(pxx,pyy,1)
coef_poly=np.polyfit(pxx,pyy,2)
# Generalized nonlinear model y = c + a exp(bx).
def gen_model(x,c,a,b): return c+a*np.exp(b*x)
gcoef,_=curve_fit(gen_model,pxx,pyy,p0=(-1,10,-0.25),maxfev=100000)
def r2(y,yp): return float(1-np.sum((y-yp)**2)/np.sum((y-np.mean(y))**2))
yh_lin=np.polyval(coef_lin,pxx); yh_poly=np.polyval(coef_poly,pxx); yh_gen=gen_model(pxx,*gcoef)
xxfit=np.linspace(pxx.min(),pxx.max(),400)
fig,ax=plt.subplots()
ax.scatter(pxx,pyy,label='задані точки',color='black')
ax.plot(xxfit,np.interp(xxfit,pxx,pyy),label='лінійна інтерполяція')
ax.plot(xxfit,cs(xxfit),label='кубічний сплайн')
ax.plot(xxfit,np.polyval(coef_lin,xxfit),label='лінійна регресія')
ax.plot(xxfit,np.polyval(coef_poly,xxfit),label='поліном 2-го степеня')
ax.plot(xxfit,gen_model(xxfit,*gcoef),label='узагальнена: c+a·exp(bx)')
ax.set(title='Практичне завдання 2.7',xlabel='x',ylabel='y'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/'pa2_07_interpolation_regression.png',dpi=160); plt.close(fig)
results['PA2_7']={'sorted_x':pxx.tolist(),'sorted_y':pyy.tolist(),
 'linear_regression':{'equation':f'y={coef_lin[0]:.8f}x+({coef_lin[1]:.8f})','coefficients':coef_lin.tolist(),'R2':r2(pyy,yh_lin)},
 'polynomial_degree_2':{'equation':f'y={coef_poly[0]:.8f}x^2+({coef_poly[1]:.8f})x+{coef_poly[2]:.8f}','coefficients':coef_poly.tolist(),'R2':r2(pyy,yh_poly)},
 'generalized_exponential':{'equation':'y=c+a*exp(b*x)','c_a_b':gcoef.tolist(),'R2':r2(pyy,yh_gen)},
 'spline':'CubicSpline through all supplied points', 'plot':'figures/pa2_07_interpolation_regression.png'}

# 8. Repeatable random sample and smooth it in three ways.
rng=np.random.default_rng(42)
random_vals=rng.uniform(0,2,50)
idx50=np.arange(50)
window=np.ones(5)/5
moving=np.convolve(random_vals,window,mode='same')
savg=savgol_filter(random_vals,7,2)
spline=UnivariateSpline(idx50,random_vals,s=4.0)(idx50)
fig,ax=plt.subplots(figsize=(8,5))
ax.plot(idx50,random_vals,'o',markersize=3,label='50 випадкових значень')
ax.plot(idx50,moving,label='ковзне середнє (5)')
ax.plot(idx50,savg,label='Savitzky-Golay (7, 2)')
ax.plot(idx50,spline,label='згладжувальний сплайн')
ax.set(title='Практичне завдання 2.8',xlabel='номер елемента',ylabel='значення'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG/'pa2_08_smoothing.png',dpi=160); plt.close(fig)
results['PA2_8']={'random_seed':42,'random_values':random_vals.tolist(),
                  'methods':['moving average window=5','Savitzky-Golay window=7, polynomial=2','smoothing spline s=4'],
                  'plot':'figures/pa2_08_smoothing.png'}

# General display outputs.
with open(OUT/'results.json','w',encoding='utf-8') as f: json.dump(results,f,ensure_ascii=False,indent=2)
with open(OUT/'summary.txt','w',encoding='utf-8') as f:
    f.write('ОБЧИСЛЮВАЛЬНА ПРАКТИКА — ВАРІАНТ 1\n\n')
    f.write('Практичне завдання 1.1\n')
    for j,v in enumerate(x): f.write(f'x={v:g}: f1={f1[j]:.6f}; f2={f2[j]:.6f}; f3={f3[j]:.6f}\n')
    f.write(f'Практичне завдання 1.2: x,y,z = {sol_linear[0]:.6f}, {sol_linear[1]:.6f}, {sol_linear[2]:.6f}\n')
    f.write(f'Практичне завдання 1.4: V1·V2={V1@V2:g}; V1×V2={np.cross(V1,V2)}; |V1|={np.linalg.norm(V1):.6f}; |sin(V1)|={np.linalg.norm(sinV1):.6f}\n')
    f.write(f'Практичне завдання 2.1, система A: x={x_a:.9f}, y={y_a:.9f}\n')
    f.write(f'Практичне завдання 2.1, система B: (x,y)=(0,1), ({x_b2:.9f},{x_b2*x_b2+1:.9f}), ({x_b3:.9f},{x_b3*x_b3+1:.9f})\n')
    f.write(f'Практичне завдання 2.2: y(3)={y3:.9f}\n')
    f.write(f'Практичне завдання 2.3: y(1)={2+np.e:.9f}\n')
    f.write(f'Практичне завдання 2.4: x(1.5)={xT:.9f}; y(1.5)={yT:.9f}; x\'(1.5)={xpT:.9f}; y\'(1.5)={ypT:.9f}\n')
    f.write(f'Практичне завдання 2.5: y\'\'(0)={s0:.12f}; y(8)={sol.y[0,-1]:.9f}; y\'(8)={sol.y[1,-1]:.9f}; y\'\'(8)={sol.y[2,-1]:.9f}\n')
    f.write('Практичне завдання 2.6: корені наведені в results.json\n')
    f.write('Усі графіки та анімація збережені в каталогах figures/ і outputs/.\n')
print('Готово. Згенеровано:', OUT/'results.json')
