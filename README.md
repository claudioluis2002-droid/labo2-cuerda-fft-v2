# Cuerda 1D con método implícito y FFT: excitación modal y observabilidad

**Trabajo Final -- Laboratorio II**  
**Facultad de Ciencias Exactas -- Universidad Nacional de Salta (UNSa)**  
**Autor:** Claudio Luis Campero  
**Repositorio:** <https://github.com>

---

## Descripción del problema

Se estudia la vibración transversal libre de una cuerda tensa homogénea de longitud L = 1,00 m con extremos fijos (y(0,t) = y(L,t) = 0), velocidad inicial nula (\(\partial_t y(x,0) = 0\)) y deformación inicial triangular de amplitud \(A = 5{,}0\text{ mm} \ll L\) con vértice en x = a:

\[\frac{\partial^2 y}{\partial t^2} = c^2 \frac{\partial^2 y}{\partial x^2}, \qquad c = \sqrt{\frac{\mathcal{T}}{\mu}} = 100{,}0\text{ m/s}\]

* **Parámetros físicos:** L = 1,00 m, tensión \(\mathcal{T} = 100{,}0\text{ N}\), densidad lineal μ = 0,010 kg/m, amplitud inicial A = 5,0 mm (f₁ = c/(2L) = 50,0 Hz).
* **Puntos de pulsación comparados:** \(a/L \in \{1/2,\; 1/3,\; 2/5\}\).
* **Sensores virtuales de observación:** \(x/L \in \{1/2,\; 1/3,\; 3/11\}\).
* **Método numérico:** Esquema implícito centrado de tres niveles con pesos espaciales (1/4, 1/2, 1/4), matriz tridiagonal resuelta mediante `scipy.linalg.solve_banded` y arranque simétrico implícito de segundo orden en n = 1.

---

## Estructura de directorios

```text
entrega_v1/
├── README.md
├── codigo/
│   └── simulacion_cuerda.py
├── resultados/
│   ├── resumen.json
│   ├── coeficientes_modales_Bn.csv
│   ├── verificacion_refinamiento_dt.csv
│   ├── verificacion_refinamiento_dx.csv
│   ├── verificacion_energia_tiempo.csv
│   ├── verificacion_energia_dt.csv
│   ├── fft_picos_vs_dt.csv
│   ├── senales_a_1_2.csv
│   ├── senales_a_1_3.csv
│   ├── senales_a_2_5.csv
│   ├── fft_a_1_2.csv
│   ├── fft_a_1_3.csv
│   └── fft_a_2_5.csv
├── figuras/
│   ├── fig1_verificacion_modo1.pdf  (.png)
│   ├── fig2_energia_discreta.pdf    (.png)
│   ├── fig3_excitacion_y_energia.pdf (.png)
│   ├── fig4_espectros_observabilidad.pdf (.png)
│   ├── fig5_dispersion_fft_dt.pdf   (.png)
│   └── fig6_comparacion_temporal.pdf (.png)
└── informe/
    ├── informe.tex
    └── informe.pdf
```

---

## Requisitos y reproducibilidad

### 1. Dependencias de Python
* Python 3.10 o superior
* `numpy`, `scipy`, `matplotlib`

### 2. Ejecutar las simulaciones y regenerar resultados/figuras
Desde la carpeta raíz del proyecto:
```bash
python3 codigo/simulacion_cuerda.py
```

### 3. Compilar el informe en LaTeX
Desde la carpeta `informe/` (utiliza rutas relativas `../figuras/`):
```bash
cd informe
pdflatex informe.tex
pdflatex informe.tex
```
---

## Revisiones incorporadas (Segunda entrega)

1. **Entrega fuente completa:** Se incluyen `informe/informe.tex`, `informe/informe.pdf` y la carpeta `figuras/` dentro del archivo comprimido para permitir la compilación directa.
2. **Análisis de energía discreta (Sección 3.2 y Apéndice C):** Se dedujo el invariante discreto exacto $\tilde{E}^{n+1/2}$ del esquema implícito con pesos $(1/4, 1/2, 1/4)$, diferenciándolo de la energía total aproximada $E_{\text{tot,aprox}}^{n+1/2}$ (que presenta oscilaciones acotadas de orden $\mathcal{O}(\Delta t^2)$ durante el intercambio entre $E_{\text{cin}}$ y $E_{\text{pot}}$ y disminuye al reducir $\Delta t$).
3. **Verificación ampliada con modo $n=1$ (Sección 3.1):** Se evaluó el error $L_2$ espacio-temporal y el retardo de fase en todo el intervalo $[0, 10\,T_1]$ mediante dos barridos independientes (primero refinando $\Delta t$ con $N_x=800$ fijo y luego refinando $\Delta x$ con $\Delta t = 10\,\mu\text{s}$ fijo), confirmando convergencia de segundo orden $\mathcal{O}(\Delta t^2, \Delta x^2)$.
4. **Picos FFT y sensor no nodal $3L/11$ (Sección 3.4, Discusión y Conclusiones):** Se compararon las frecuencias medidas en la FFT frente a $f_n = nc/(2L)$ hasta $n=28$, comprobando que el atraso espectral por dispersión numérica se reduce al disminuir $\Delta t$, y se precisó cómo el sensor en $x/L = 3/11$ permite detectar el modo $n=6$ ($300\text{ Hz}$) cuando es excitado ($a/L = 2/5$), pese a estar oculto simultáneamente en $L/2$ y $L/3$.

---

## Alcance y limitaciones del modelo

El modelo lineal de ondas 1D supone pequeñas pendientes ($A/L = 0{,}005 \ll 1$), tensión uniforme e idealidad sin pérdidas. No contempla amortiguamiento viscoso con el aire, disipación en los extremos ni rigidez a la flexión, efectos que en una cuerda física atenuarían progresivamente los armónicos superiores y producirían un ligero ensanchamiento inarmónico en alta frecuencia.

