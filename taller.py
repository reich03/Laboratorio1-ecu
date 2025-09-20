import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import pandas as pd

plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class ModelosLogisticos:
    def __init__(self, k, N, a1, a2, b):
        self.k = k
        self.N = N
        self.a1 = a1
        self.a2 = a2
        self.b = b
    
    def modelo_recoleccion_constante(self, p, t):
        return self.k * p * (1 - p/self.N) - self.a1
    
    def modelo_recoleccion_periodica_a1(self, p, t):
        return self.k * p * (1 - p/self.N) - self.a1 * (1 + np.sin(self.b * t))
    
    def modelo_recoleccion_periodica_a2(self, p, t):
        return self.k * p * (1 - p/self.N) - self.a2 * (1 + np.sin(self.b * t))
    
    def resolver_modelos(self, p0_values, t_span=(0, 50), num_points=1000):
        t = np.linspace(t_span[0], t_span[1], num_points)
        
        resultados = {
            'tiempo': t,
            'modelo1': {},  
            'modelo2': {},  
            'modelo3': {}   
        }
        
        for p0 in p0_values:
            sol1 = odeint(self.modelo_recoleccion_constante, p0, t)
            resultados['modelo1'][f'p0={p0}'] = sol1.flatten()
            
            sol2 = odeint(self.modelo_recoleccion_periodica_a1, p0, t)
            resultados['modelo2'][f'p0={p0}'] = sol2.flatten()
            
            sol3 = odeint(self.modelo_recoleccion_periodica_a2, p0, t)
            resultados['modelo3'][f'p0={p0}'] = sol3.flatten()
        
        return resultados
    
    def analisis_puntos_equilibrio(self):
        print("=== ANÁLISIS DE PUNTOS DE EQUILIBRIO ===")
        print(f"Parámetros: k={self.k}, N={self.N}, a1={self.a1}")
        
        A = self.k / self.N
        B = -self.k
        C = self.a1
        
        discriminante = B**2 - 4*A*C
        
        print(f"Ecuación cuadrática: {A:.4f}p² + {B:.4f}p + {C:.4f} = 0")
        print(f"Discriminante: {discriminante:.4f}")
        
        if discriminante > 0:
            p1 = (-B + np.sqrt(discriminante)) / (2*A)
            p2 = (-B - np.sqrt(discriminante)) / (2*A)
            print(f"Dos puntos de equilibrio: p1 = {p1:.4f}, p2 = {p2:.4f}")
            
            if 0 < p1 < self.N:
                print(f"p1 = {p1:.4f} es un punto de equilibrio válido")
            if 0 < p2 < self.N:
                print(f"p2 = {p2:.4f} es un punto de equilibrio válido")
                
        elif discriminante == 0:
            p = -B / (2*A)
            print(f"Un punto de equilibrio: p = {p:.4f}")
        else:
            print("No hay puntos de equilibrio reales")
        
        a_max = self.k * self.N / 4
        print(f"Recolección máxima sostenible: a_max = {a_max:.4f}")
        
        if self.a1 > a_max:
            print("⚠️  ADVERTENCIA: La recolección excede el máximo sostenible!")
        
        return discriminante
    
    def graficar_resultados(self, resultados, p0_values):
        t = resultados['tiempo']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        ax1 = axes[0, 0]
        for p0 in p0_values:
            ax1.plot(t, resultados['modelo1'][f'p0={p0}'], 
                    label=f'p₀ = {p0}', linewidth=2)
        ax1.set_title('Modelo 1: Recolección Constante\ndp/dt = kp(1-p/N) - a₁')
        ax1.set_xlabel('Tiempo (t)')
        ax1.set_ylabel('Población (p)')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax1.axhline(y=self.N, color='red', linestyle='--', alpha=0.7, label='Capacidad N')
        
        ax2 = axes[0, 1]
        for p0 in p0_values:
            ax2.plot(t, resultados['modelo2'][f'p0={p0}'], 
                    label=f'p₀ = {p0}', linewidth=2)
        ax2.set_title('Modelo 2: Recolección Periódica (a₁)\ndp/dt = kp(1-p/N) - a₁(1+sen(bt))')
        ax2.set_xlabel('Tiempo (t)')
        ax2.set_ylabel('Población (p)')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.axhline(y=self.N, color='red', linestyle='--', alpha=0.7)
        
        ax3 = axes[1, 0]
        for p0 in p0_values:
            ax3.plot(t, resultados['modelo3'][f'p0={p0}'], 
                    label=f'p₀ = {p0}', linewidth=2)
        ax3.set_title('Modelo 3: Recolección Periódica (a₂)\ndp/dt = kp(1-p/N) - a₂(1+sen(bt))')
        ax3.set_xlabel('Tiempo (t)')
        ax3.set_ylabel('Población (p)')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        ax3.axhline(y=self.N, color='red', linestyle='--', alpha=0.7)
        
        ax4 = axes[1, 1]
        p0_comp = p0_values[1] 
        ax4.plot(t, resultados['modelo1'][f'p0={p0_comp}'], 
                label='Recolección Constante', linewidth=2)
        ax4.plot(t, resultados['modelo2'][f'p0={p0_comp}'], 
                label='Recolección Periódica (a₁)', linewidth=2)
        ax4.plot(t, resultados['modelo3'][f'p0={p0_comp}'], 
                label='Recolección Periódica (a₂)', linewidth=2)
        ax4.set_title(f'Comparación de Modelos (p₀ = {p0_comp})')
        ax4.set_xlabel('Tiempo (t)')
        ax4.set_ylabel('Población (p)')
        ax4.grid(True, alpha=0.3)
        ax4.legend()
        ax4.axhline(y=self.N, color='red', linestyle='--', alpha=0.7, label='Capacidad N')
        
        plt.tight_layout()
        plt.show()
        
        self.graficar_campo_direccional()
        
        self.graficar_recoleccion_periodica()
    
    def graficar_campo_direccional(self):
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        t_vals = np.linspace(0, 20, 20)
        p_vals = np.linspace(0, self.N * 1.2, 15)
        T, P = np.meshgrid(t_vals, p_vals)
        
        DT = np.ones_like(T)
        DP = self.k * P * (1 - P/self.N) - self.a1
        
        M = np.sqrt(DT**2 + DP**2)
        DT_norm = DT / M
        DP_norm = DP / M
        
        ax.quiver(T, P, DT_norm, DP_norm, alpha=0.6)
        
        p_equilibrios = []
        A = self.k / self.N
        B = -self.k
        C = self.a1
        discriminante = B**2 - 4*A*C
        
        if discriminante >= 0:
            p1 = (-B + np.sqrt(discriminante)) / (2*A)
            p2 = (-B - np.sqrt(discriminante)) / (2*A)
            if 0 <= p1 <= self.N * 1.2:
                ax.axhline(y=p1, color='red', linestyle='-', linewidth=2, 
                          label=f'Equilibrio p = {p1:.2f}')
            if 0 <= p2 <= self.N * 1.2 and abs(p1 - p2) > 0.01:
                ax.axhline(y=p2, color='orange', linestyle='-', linewidth=2, 
                          label=f'Equilibrio p = {p2:.2f}')
        
        ax.axhline(y=self.N, color='blue', linestyle='--', linewidth=2, 
                  label=f'Capacidad N = {self.N}')
        ax.set_xlabel('Tiempo (t)')
        ax.set_ylabel('Población (p)')
        ax.set_title('Campo Direccional - Modelo de Recolección Constante')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.show()
    
    def graficar_recoleccion_periodica(self):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        t = np.linspace(0, 20, 1000)
        
        recoleccion_a1 = self.a1 * (1 + np.sin(self.b * t))
        ax1.plot(t, recoleccion_a1, 'b-', linewidth=2, label=f'a₁(1 + sen({self.b}t))')
        ax1.axhline(y=self.a1, color='red', linestyle='--', alpha=0.7, label=f'a₁ = {self.a1}')
        ax1.set_title('Función de Recolección Periódica (a₁)')
        ax1.set_ylabel('Recolección')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        recoleccion_a2 = self.a2 * (1 + np.sin(self.b * t))
        ax2.plot(t, recoleccion_a2, 'g-', linewidth=2, label=f'a₂(1 + sen({self.b}t))')
        ax2.axhline(y=self.a2, color='red', linestyle='--', alpha=0.7, label=f'a₂ = {self.a2}')
        ax2.set_title('Función de Recolección Periódica (a₂)')
        ax2.set_xlabel('Tiempo (t)')
        ax2.set_ylabel('Recolección')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        plt.show()

def ejecutar_laboratorio(grupo=1):
    parametros_grupos = {
        1: {'k': 0.25, 'N': 4, 'a1': 0.16, 'a2': 0.25, 'b': 0.25},
        2: {'k': 0.5, 'N': 2, 'a1': 0.21, 'a2': 0.25, 'b': 0.25},
        3: {'k': 0.2, 'N': 5, 'a1': 0.21, 'a2': 0.25, 'b': 0.25},
        4: {'k': 0.2, 'N': 5, 'a1': 0.16, 'a2': 0.25, 'b': 0.25},
        5: {'k': 0.25, 'N': 4, 'a1': 0.09, 'a2': 0.25, 'b': 0.25},
        6: {'k': 0.2, 'N': 5, 'a1': 0.09, 'a2': 0.25, 'b': 0.25},
        7: {'k': 0.5, 'N': 2, 'a1': 0.16, 'a2': 0.25, 'b': 0.25},
        8: {'k': 0.2, 'N': 5, 'a1': 0.24, 'a2': 0.25, 'b': 0.25},
        9: {'k': 0.25, 'N': 4, 'a1': 0.21, 'a2': 0.25, 'b': 0.25},
        10: {'k': 0.5, 'N': 2, 'a1': 0.09, 'a2': 0.25, 'b': 0.25}
    }
    
    params = parametros_grupos[grupo]
    
    print(f"=== LABORATORIO EDO - GRUPO {grupo} ===")
    print(f"Parámetros seleccionados:")
    for key, value in params.items():
        print(f"  {key} = {value}")
    print("\n")
    
    modelo = ModelosLogisticos(params['k'], params['N'], params['a1'], params['a2'], params['b'])
    
    modelo.analisis_puntos_equilibrio()
    print("\n")
    
    condiciones_iniciales = [0.5, 1.0, 2.0, 3.0, params['N']*0.8]
    
    print("Resolviendo sistemas de ecuaciones diferenciales...")
    resultados = modelo.resolver_modelos(condiciones_iniciales, t_span=(0, 30))
    
    print("Generando gráficas...")
    modelo.graficar_resultados(resultados, condiciones_iniciales)
    
    print("=== ANÁLISIS CUANTITATIVO ===")
    t_final = 25  
    idx_final = int(len(resultados['tiempo']) * 0.8) 
    
    print(f"Población final (t = {t_final}) para diferentes condiciones iniciales:")
    for p0 in condiciones_iniciales:
        p_final_1 = resultados['modelo1'][f'p0={p0}'][idx_final]
        p_final_2 = resultados['modelo2'][f'p0={p0}'][idx_final]
        p_final_3 = resultados['modelo3'][f'p0={p0}'][idx_final]
        
        print(f"  p₀ = {p0}:")
        print(f"    Modelo 1 (constante): {p_final_1:.4f}")
        print(f"    Modelo 2 (periódico a₁): {p_final_2:.4f}")
        print(f"    Modelo 3 (periódico a₂): {p_final_3:.4f}")
    
    return modelo, resultados

if __name__ == "__main__":
    GRUPO = 3
    modelo, resultados = ejecutar_laboratorio(GRUPO)