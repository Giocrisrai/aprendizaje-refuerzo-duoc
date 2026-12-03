"""Unidad C: cuando la tabla no alcanza y el valor se aproxima con una función.

Se usa en los notebooks 12 (aproximación lineal), 13 (DQN) y 14 (REINFORCE).
Todo está escrito con numpy para que se vea cada cuenta; no hace falta
PyTorch ni GPU, y cada entrenamiento termina en segundos en Colab.

Contenido:
  * `CaminataAleatoria`: el paseo de 19 casillas (Sutton y Barto, ej. 6.2 y 7.1),
    con valores verdaderos conocidos para medir el error de una aproximación.
  * Rasgos (features): uno-caliente, agregación, polinomio y teselas (tile coding).
  * `RedDensa` y `Adam`: un perceptrón multicapa pequeño con retropropagación a mano.
  * `MemoriaRepeticion`: el buffer de experiencia de DQN.
  * Política softmax lineal para REINFORCE.

Notación (la de Sutton y Barto, 2.ª ed., caps. 9–13):
    v̂(s, w) = wᵀ x(s)                    valor aproximado, lineal en los pesos
    q̂(s, a, w)                           valor de acción aproximado
    π(a | s, θ) = softmax(θᵀ x(s))_a      política parametrizada
"""

from __future__ import annotations

import os

import numpy as np

# ---------------------------------------------------------------------------
# Modo rápido para la integración continua
# ---------------------------------------------------------------------------


def modo_rapido() -> bool:
    """True si la variable de entorno RL_CURSO_RAPIDO vale 1.

    La usa solo la verificación automática del repositorio para acortar los
    entrenamientos. En clase y en Colab no está definida.
    """
    return os.environ.get("RL_CURSO_RAPIDO", "") == "1"


def presupuesto(normal: int, rapido: int) -> int:
    """Devuelve `normal`, o `rapido` si está activo el modo rápido."""
    return rapido if modo_rapido() else normal


# ---------------------------------------------------------------------------
# Paseo aleatorio de 19 casillas (predicción, con respuesta conocida)
# ---------------------------------------------------------------------------


class CaminataAleatoria:
    """Casillas 0..n-1, se parte al medio y se mueve a izquierda o derecha al azar.

    Salir por la izquierda da −1 y salir por la derecha da +1; todo otro paso da 0.
    Con γ = 1 el valor verdadero de la política al azar es lineal en la casilla:
        v_π(s) = 2 (s + 1) / (n + 1) − 1.
    """

    def __init__(self, n: int = 19, seed: int | None = None):
        self.n = n
        self.rng = np.random.default_rng(seed)

    def reset(self) -> int:
        self.s = self.n // 2
        return self.s

    def step(self):
        """No hay acción que elegir: el episodio sigue la política al azar."""
        self.s += 1 if self.rng.random() < 0.5 else -1
        if self.s < 0:
            return None, -1.0, True
        if self.s >= self.n:
            return None, 1.0, True
        return self.s, 0.0, False

    def valores_verdaderos(self) -> np.ndarray:
        s = np.arange(self.n)
        return 2 * (s + 1) / (self.n + 1) - 1


def rasgos_uno_caliente(n: int):
    """x(s) = e_s. Con estos rasgos, la aproximación lineal es exactamente la tabla."""

    def x(s: int) -> np.ndarray:
        v = np.zeros(n)
        v[s] = 1.0
        return v

    return x


def rasgos_agregacion(n: int, grupos: int):
    """x(s) = e_g con g el grupo de s. Todas las casillas de un grupo comparten valor."""
    borde = np.linspace(0, n, grupos + 1)

    def x(s: int) -> np.ndarray:
        v = np.zeros(grupos)
        v[min(int(np.searchsorted(borde, s, side="right")) - 1, grupos - 1)] = 1.0
        return v

    return x


def rasgos_polinomio(n: int, grado: int):
    """x(s) = (1, z, z², …, z^grado) con z = s / (n − 1) en [0, 1]."""

    def x(s: int) -> np.ndarray:
        z = s / (n - 1)
        return z ** np.arange(grado + 1)

    return x


def td0_lineal(entorno, x, episodios: int, alpha: float, gamma: float = 1.0, seed: int = 0):
    """TD(0) semi-gradiente para estimar v_π con v̂(s, w) = wᵀ x(s).

        δ = R + γ v̂(S′, w) − v̂(S, w)        (v̂ del terminal = 0)
        w ← w + α δ x(S)

    Devuelve los pesos y el error cuadrático medio contra el valor verdadero
    después de cada episodio.
    """
    entorno.rng = np.random.default_rng(seed)
    d = len(x(0))
    w = np.zeros(d)
    verdad = entorno.valores_verdaderos()
    X = np.array([x(s) for s in range(entorno.n)])
    errores = np.empty(episodios)
    for ep in range(episodios):
        s = entorno.reset()
        termino = False
        while not termino:
            s2, r, termino = entorno.step()
            futuro = 0.0 if termino else gamma * float(w @ x(s2))
            delta = r + futuro - float(w @ x(s))
            w += alpha * delta * x(s)
            s = s2
        errores[ep] = float(np.sqrt(np.mean((X @ w - verdad) ** 2)))
    return w, errores


# ---------------------------------------------------------------------------
# Teselas (tile coding) para estados continuos
# ---------------------------------------------------------------------------


class Teselas:
    """Varias grillas desplazadas sobre un estado continuo.

    Cada grilla ("teselado") corta cada dimensión en `cortes` tramos entre
    `bajo` y `alto`. Las grillas están corridas una fracción de tramo entre sí,
    así que dos estados cercanos comparten casi todas sus teselas y dos lejanos
    casi ninguna. El vector de rasgos es binario, con exactamente `n_teselados`
    unos; por eso se guarda solo la lista de índices activos.

    Con un solo teselado esto es la agregación en cajas del notebook 11.
    """

    def __init__(self, bajo, alto, cortes: int = 8, n_teselados: int = 8, seed: int = 0):
        self.bajo = np.asarray(bajo, dtype=float)
        self.alto = np.asarray(alto, dtype=float)
        self.cortes = int(cortes)
        self.n_teselados = int(n_teselados)
        self.dim = len(self.bajo)
        self.ancho = (self.alto - self.bajo) / self.cortes
        rng = np.random.default_rng(seed)
        # desplazamientos en fracciones de tramo, distintos por dimensión
        self.desplazamiento = rng.random((self.n_teselados, self.dim)) * self.ancho
        celdas = (self.cortes + 1) ** self.dim
        self.n_rasgos = self.n_teselados * celdas
        self._potencias = (self.cortes + 1) ** np.arange(self.dim)

    def activos(self, estado) -> np.ndarray:
        """Índices de las teselas activas (uno por teselado)."""
        z = np.clip(np.asarray(estado, dtype=float), self.bajo, self.alto - 1e-9)
        celdas = ((z - self.bajo + self.desplazamiento) // self.ancho).astype(int)
        celdas = np.clip(celdas, 0, self.cortes)
        locales = celdas @ self._potencias
        return np.arange(self.n_teselados) * (self.cortes + 1) ** self.dim + locales


# ---------------------------------------------------------------------------
# Red densa con retropropagación a mano, y Adam
# ---------------------------------------------------------------------------


class RedDensa:
    """Perceptrón multicapa con ReLU en las capas ocultas y salida lineal.

    `capas=(4, 64, 64, 2)` son 4 entradas, dos capas ocultas de 64 y 2 salidas.
    Los pesos se guardan en la lista `parametros` = [W1, b1, W2, b2, ...].
    """

    def __init__(self, capas, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.parametros: list[np.ndarray] = []
        for entra, sale in zip(capas[:-1], capas[1:]):
            # inicialización de He para ReLU
            self.parametros.append(rng.normal(0, np.sqrt(2.0 / entra), size=(entra, sale)))
            self.parametros.append(np.zeros(sale))

    def copia(self) -> RedDensa:
        nueva = object.__new__(RedDensa)
        nueva.parametros = [p.copy() for p in self.parametros]
        return nueva

    def cargar(self, otra: RedDensa) -> None:
        for p, q in zip(self.parametros, otra.parametros):
            p[...] = q

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.adelante(X)[0]

    def adelante(self, X: np.ndarray):
        """Salida y lo que hace falta guardar para retropropagar."""
        h = np.atleast_2d(np.asarray(X, dtype=float))
        activaciones = [h]
        n = len(self.parametros) // 2
        for k in range(n):
            W, b = self.parametros[2 * k], self.parametros[2 * k + 1]
            z = h @ W + b
            h = np.maximum(z, 0.0) if k < n - 1 else z
            activaciones.append(h)
        return h, activaciones

    def atras(self, activaciones, grad_salida: np.ndarray) -> list[np.ndarray]:
        """Gradiente de la pérdida respecto de cada parámetro, dada ∂L/∂salida."""
        n = len(self.parametros) // 2
        grads: list[np.ndarray] = [np.empty(0)] * len(self.parametros)
        g = grad_salida
        for k in reversed(range(n)):
            entrada = activaciones[k]
            grads[2 * k] = entrada.T @ g
            grads[2 * k + 1] = g.sum(axis=0)
            if k > 0:
                g = (g @ self.parametros[2 * k].T) * (activaciones[k] > 0)
        return grads


class Adam:
    """Descenso de gradiente con Adam (Kingma y Ba, 2015)."""

    def __init__(self, parametros, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
        self.parametros = parametros
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in parametros]
        self.v = [np.zeros_like(p) for p in parametros]
        self.t = 0

    def paso(self, grads) -> None:
        self.t += 1
        for p, g, m, v in zip(self.parametros, grads, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g
            v[...] = self.b2 * v + (1 - self.b2) * g * g
            m_hat = m / (1 - self.b1**self.t)
            v_hat = v / (1 - self.b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def grad_huber(error: np.ndarray, delta: float = 1.0) -> np.ndarray:
    """Derivada de la pérdida de Huber: el error, recortado a [−delta, delta]."""
    return np.clip(error, -delta, delta)


# ---------------------------------------------------------------------------
# Memoria de repetición (replay buffer)
# ---------------------------------------------------------------------------


class MemoriaRepeticion:
    """Guarda las últimas `capacidad` transiciones y entrega minilotes al azar."""

    def __init__(self, capacidad: int, dim_estado: int, seed: int = 0):
        self.capacidad = int(capacidad)
        self.S = np.zeros((capacidad, dim_estado))
        self.A = np.zeros(capacidad, dtype=int)
        self.R = np.zeros(capacidad)
        self.S2 = np.zeros((capacidad, dim_estado))
        self.terminal = np.zeros(capacidad)
        self.i = 0
        self.lleno = False
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.capacidad if self.lleno else self.i

    def guardar(self, s, a, r, s2, terminal: bool) -> None:
        self.S[self.i], self.A[self.i], self.R[self.i] = s, a, r
        self.S2[self.i], self.terminal[self.i] = s2, float(terminal)
        self.i = (self.i + 1) % self.capacidad
        self.lleno = self.lleno or self.i == 0

    def muestra(self, n: int):
        idx = self.rng.integers(0, len(self), size=n)
        return self.S[idx], self.A[idx], self.R[idx], self.S2[idx], self.terminal[idx]


def objetivo_dqn(R, S2_q_objetivo, terminal, gamma: float) -> np.ndarray:
    """y = R + γ (1 − terminal) max_a′ q̂(S′, a′; w⁻).

    `S2_q_objetivo` son los valores de la red objetivo en S′ (una fila por
    transición). Si el episodio terminó de verdad, no se suma futuro. Si solo
    se cortó por tiempo (truncado), sí: el estado siguiente existe.
    """
    return R + gamma * (1.0 - terminal) * S2_q_objetivo.max(axis=1)


# Escala aproximada de cada número de CartPole, para que la red reciba valores de orden 1.
ESCALA_CARTPOLE = np.array([2.4, 3.0, 0.21, 3.0])


# ---------------------------------------------------------------------------
# Gradiente de política: softmax lineal y retornos
# ---------------------------------------------------------------------------


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def retornos_descontados(recompensas, gamma: float) -> np.ndarray:
    """G_t = R_{t+1} + γ R_{t+2} + γ² R_{t+3} + …, para cada t del episodio.

    Se calcula de atrás hacia adelante: G_t = R_{t+1} + γ G_{t+1}.
    `recompensas[t]` es R_{t+1}, la recompensa que llega después de la acción A_t.
    """
    r = np.asarray(recompensas, dtype=float)
    G = np.zeros_like(r)
    acumulado = 0.0
    for t in reversed(range(len(r))):
        acumulado = r[t] + gamma * acumulado
        G[t] = acumulado
    return G


def grad_log_softmax_lineal(theta: np.ndarray, x: np.ndarray, a: int) -> np.ndarray:
    """∇_θ log π(a | s, θ) para π = softmax(θᵀ x).

    Con θ de forma (d, n_acciones): ∇ = x (e_a − π)ᵀ, una matriz (d, n_acciones).
    """
    pi = softmax(x @ theta)
    e_a = np.zeros_like(pi)
    e_a[a] = 1.0
    return np.outer(x, e_a - pi)


def rasgos_cartpole(observacion) -> np.ndarray:
    """(1, observación escalada): sesgo más los cuatro números de CartPole."""
    return np.concatenate(([1.0], np.asarray(observacion, dtype=float) / ESCALA_CARTPOLE))
