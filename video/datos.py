"""Calcula lo que muestra el video con los módulos y los notebooks del curso.

Nada está escrito a mano: el héroe, el acantilado y CartPole se entrenan aquí mismo.
Cada afirmación del video se comprueba antes de dibujar; si deja de cumplirse, falla.
No usa ni muestra los ejercicios de los estudiantes.
"""

import ast
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "notebooks"))

import grilla  # noqa: E402
import rl_utils  # noqa: E402
from rl_profundo import ESCALA_CARTPOLE, RedDensa  # noqa: E402

EPISODIOS_HEROE = (1, 2, 3, 5, 10, 20, 40, 80)
SEMILLAS = range(10)
PARTIDAS = 20


def exigir(condicion, mensaje: str) -> None:
    if not condicion:
        raise SystemExit(f"El video afirmaría algo que no se cumple: {mensaje}")


def funciones_del_notebook(nombre: str) -> dict:
    """Funciones de la celda que entrena en un notebook, sin ejecutar sus entrenamientos.

    De las demás celdas solo toma las importaciones, nunca las funciones de los estudiantes.
    """
    celdas = json.loads((RAIZ / "notebooks" / nombre).read_text(encoding="utf-8"))["cells"]
    cuerpo: list = []
    for celda in celdas:
        codigo = "".join(celda["source"])
        if celda["cell_type"] != "code":
            continue
        entrena = "import gymnasium as gym" in codigo
        for n in ast.parse(codigo).body:
            constante = isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "").isupper()
            if isinstance(n, ast.Import | ast.ImportFrom) or (
                entrena and (constante or isinstance(n, ast.FunctionDef))
            ):
                cuerpo.append(n)
    espacio: dict = {}
    exec(compile(ast.Module(cuerpo, []), f"<{nombre}>", "exec"), espacio)
    return espacio


# --- La grilla del héroe (notebook 01) -------------------------------------------


def heroe() -> dict:
    """Recorridos reales del entrenamiento, y el valor de cada casilla en ese momento."""
    inicio = grilla.inicio_clase()
    original, pasos = grilla.actuar, []

    def anotar(estado, accion, costo_paso=-1.0):
        resultado = original(estado, accion, costo_paso=costo_paso)
        pasos.append((estado.pos, resultado[0].pos, resultado[2]))
        return resultado

    grilla.actuar = anotar
    try:
        _, retornos = grilla.q_learning(inicio, semilla=0)
    finally:
        grilla.actuar = original

    # Un episodio termina al llegar a una casilla final o al cumplir 12 pasos.
    recorridos, actual = [], []
    for desde, hasta, termino in pasos:
        actual = actual or [desde]
        actual.append(hasta)
        if termino or len(actual) == 13:
            recorridos.append(actual)
            actual = []
    exigir(len(recorridos) == len(retornos), "un recorrido por episodio")

    episodios = []
    for n in EPISODIOS_HEROE:
        # Con la misma semilla, entrenar n episodios repite exactamente los primeros n.
        Q, _ = grilla.q_learning(inicio, episodios=n, semilla=0)
        valores = [[float(Q[f, c].max()) if (f, c) in Q else 0 for c in range(3)] for f in range(3)]
        episodios.append({"n": n, "path": recorridos[n - 1], "values": valores})

    Q, _ = grilla.q_learning(inicio, semilla=0)
    camino, retorno, llego = grilla.camino_greedy(Q, inicio)
    exigir(llego and retorno == 997 and len(camino) == 5, "el héroe llega por el camino corto")
    tipos = {grilla.TROFEO: "goal", grilla.ZOMBI: "zombie", grilla.VACIO: ""}
    return {
        "map": [[tipos[c] for c in fila] for fila in grilla.MAPA_CLASE],
        "episodes": episodios,
        "returns": retornos.tolist(),
        "best": camino,
        "score": retorno,
    }


# --- El acantilado (notebook 02) --------------------------------------------------


def camino_acantilado(Q) -> list:
    entorno = rl_utils.CliffWalking(seed=0)
    s, fin, camino = entorno.reset(), False, [(3, 0)]
    while not fin:
        s, _, fin, _ = entorno.step(int(Q[s].argmax()))
        camino.append(divmod(s, 12))
    return camino


def acantilado() -> tuple[dict, dict]:
    agentes, curvas = [], []
    for nombre, algoritmo in (("Q-learning", "q_learning"), ("SARSA", "sarsa")):
        retornos, evaluacion, tablas, caidas = [], [], [], 0
        for semilla in SEMILLAS:
            Q, log = rl_utils.entrenar(algoritmo, eps_inicial=0.1, decaimiento=False, seed=semilla)
            retornos.append(log.retorno.to_numpy())
            caidas += int(log.caidas.sum())
            evaluacion.append(rl_utils.evaluar_greedy(Q, seed=1000 + semilla).mean())
            tablas.append(Q)
        suave = np.array([rl_utils.media_movil(r, 20) for r in retornos])
        # t de Student con 9 grados de libertad: intervalo del 95 % con 10 semillas
        ic = 2.262 * suave.std(axis=0, ddof=1) / np.sqrt(len(suave))
        media = suave.mean(axis=0)
        agentes.append(
            {
                "name": nombre,
                "path": camino_acantilado(tablas[1]),
                "training": float(np.median(np.array(retornos)[:, -50:].mean(axis=1))),
                "exam": float(np.median(evaluacion)),
                # sin llegar, el episodio se corta a los 200 pasos
                "arrived": int(np.sum(np.array(evaluacion) > -100)),
                "total": len(SEMILLAS),
                "falls": caidas,
            }
        )
        curvas.append(
            {
                "name": nombre,
                "mean": media[::4].tolist(),
                "low": (media - ic)[::4].tolist(),
                "high": (media + ic)[::4].tolist(),
            }
        )
    q, sarsa = agentes
    exigir(q["falls"] > sarsa["falls"], "Q-learning cae más veces mientras practica")
    exigir(sarsa["training"] > q["training"], "SARSA gana mientras entrena")
    exigir(q["exam"] > sarsa["exam"], "Q-learning gana en la evaluación")
    exigir(q["exam"] == -13 and q["arrived"] == q["total"], "Q-learning encuentra siempre el camino más corto")
    exigir({f for f, _ in q["path"][1:-1]} == {2}, "Q-learning camina junto al borde")
    exigir(min(f for f, _ in sarsa["path"]) < 2, "SARSA se aleja del borde")
    return {"agents": agentes}, {"series": curvas, "every": 4}


# --- CartPole (notebooks 11 y 13) -------------------------------------------------


def jugar(politica, semilla: int) -> list:
    """Juega una partida y devuelve (posición del carro, ángulo del palo) en cada paso."""
    entorno = gym.make("CartPole-v1")
    observacion, _ = entorno.reset(seed=semilla)
    cuadros, fin = [observacion[[0, 2]].tolist()], False
    while not fin:
        observacion, _, termino, truncado, _ = entorno.step(politica(observacion))
        cuadros.append(observacion[[0, 2]].tolist())
        fin = termino or truncado
    entorno.close()
    return cuadros


def entrenar_red(semilla: int):
    """El DQN del notebook 13, con sus mismos 50 000 pasos."""
    red, mejor, retornos = funciones_del_notebook("13_dqn.ipynb")["dqn"](semilla=semilla)
    return red.parametros, mejor.parametros, retornos.tolist()


def cartpole(redes) -> tuple[dict, dict]:
    tabla = funciones_del_notebook("11_cartpole.ipynb")
    Q, retornos_tabla = tabla["entrenar"]()

    def politica_red(parametros):
        red = object.__new__(RedDensa)
        red.parametros = parametros
        return lambda o: int(np.argmax(red(o / ESCALA_CARTPOLE)[0]))

    azar = np.random.default_rng(0)

    def politica_tabla(o):
        estado = tabla["caja"](o)  # en una caja nunca vista juega al azar, como el notebook
        return int(np.argmax(Q[estado])) if estado in Q else int(azar.integers(2))

    semillas = range(90_000, 90_000 + PARTIDAS)

    def medir(politica):
        partidas = [jugar(politica, s) for s in semillas]
        return partidas[0], float(np.mean([len(p) - 1 for p in partidas]))

    corridas = []
    for ultima, mejor, retornos in redes:
        partida, puntaje = medir(politica_red(mejor))
        corridas.append(
            {
                "smooth": rl_utils.media_movil(retornos, 20).tolist(),
                "games": len(retornos),
                "best": puntaje,
                "last": medir(politica_red(ultima))[1],
                "frames": partida,
            }
        )
    elegida = max(corridas, key=lambda c: c["best"])
    jugadores = []
    for nombre, politica, entrenamiento in (
        ("Random moves", lambda o: int(azar.integers(2)), "no training"),
        (
            "Q-table",
            politica_tabla,
            f"{len(retornos_tabla):,} practice games",
        ),
    ):
        partida, puntaje = medir(politica)
        jugadores.append(
            {"name": nombre, "training": entrenamiento, "score": puntaje, "frames": partida}
        )
    jugadores.append(
        {
            "name": "Neural network",
            "training": f"{elegida['games']:,} practice games",
            "score": elegida["best"],
            "frames": elegida["frames"],
        }
    )
    puntajes = [j["score"] for j in jugadores]
    exigir(puntajes[0] < puntajes[1] < puntajes[2], "azar < tabla < mejor red")
    exigir(all(c["games"] < 1000 for c in corridas), "la red practica mucho menos que la tabla")
    mejores = [c["best"] for c in corridas]
    exigir(max(mejores) - min(mejores) > 20, "las tres corridas dan resultados distintos")
    for c in corridas:
        del c["frames"]
    return {"players": jugadores}, {"runs": corridas}


def calcular() -> dict:
    with ProcessPoolExecutor(4) as grupo:
        redes = grupo.map(entrenar_red, range(3))
        tablas = grupo.submit(acantilado)
        carros, corridas = cartpole(redes)
        acantilados, curvas = tablas.result()
    return {"hero": heroe(), "cliff": acantilados, "curves": curvas, "poles": carros, "seeds": corridas}


if __name__ == "__main__":
    print(json.dumps(calcular()))
