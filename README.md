# Aprendizaje por Refuerzo: métricas, técnicas y desafío

> **English summary.** Reinforcement learning course material at Duoc UC (Puerto Montt): notebooks, modules and data that run in Colab. Unit A covers tabular Q-learning, evaluation metrics and a group challenge; Unit B covers evolutionary search (genetic algorithms, genetic programming, neuroevolution); Unit C covers function approximation (semi-gradient TD with tile coding, a NumPy DQN, and REINFORCE with a baseline). Everything runs on CPU with numpy and Gymnasium. Notebooks and text are licensed CC BY-NC-SA 4.0; the `.py` code is MIT. The rest of this document is in Spanish.
>
> **[Watch the explainer video](https://giocrisrai.github.io/aprendizaje-refuerzo-duoc/)** (2 minutes, in English, no sound): agents that learn to find a trophy, avoid a cliff and balance a pole, trained with the code in this repository.

**Machine Learning · Duoc UC, Escuela de Informática y Telecomunicaciones (Puerto Montt)**
Material del profesor Giocrisrai Godoy Bonillo.

Este repositorio alcanza para la clase. Trae las tres unidades, los módulos de Python y los CSV. En Colab no se sube ningún archivo aparte: la primera celda de cada notebook prepara el entorno.

[![Verificar material](https://github.com/Giocrisrai/aprendizaje-refuerzo-duoc/actions/workflows/verificar.yml/badge.svg)](https://github.com/Giocrisrai/aprendizaje-refuerzo-duoc/actions/workflows/verificar.yml)

## Mapa del curso

| Bloque | Notebooks | Pregunta | Qué es |
|---|---|---|---|
| **Unidad A** · RL tabular | 01 → 05 | ¿Cómo aprende un agente con una tabla, y cómo se mide si aprendió? | clase (01–03), tarea (04 y ejercicios del 01), trabajo en grupo (05) |
| **Unidad B** · búsqueda evolutiva | 06 → 08 | ¿Y si la política se busca sin tabla Q? | clase con un ejercicio en blanco en cada notebook |
| **Juegos clásicos** | 09 → 11 | ¿Es el mismo ciclo en otros juegos? | para mostrar; no son tarea |
| **Unidad C** · aproximación de funciones | 12 → 14 | ¿Qué se hace cuando el estado no cabe en una tabla? | clase con dos ejercicios en blanco en cada notebook |

Orden sugerido: **A → B → juegos → C**. La Unidad C parte donde termina el 11 (CartPole cortado en cajas), así que conviene proyectar el 11 antes del 12. Los juegos 09 y 10 se pueden mostrar también justo después del 01.

En todo el curso:

- **Se muestra** quiere decir que el notebook viene resuelto, con el resultado en pantalla.
- **Tarea** son las celdas en blanco: la función lanza `NotImplementedError` hasta que se completa. La celda **Comprobar** avisa si falta o si está mal, y el resto del notebook sigue. La celda **Solución** está plegada detrás de un título: doble clic para abrirla. Conviene intentar antes.
- **Trabajo** es el notebook 05, en grupo.

## Unidad A — RL tabular y el desafío

Van en el orden de la clase.

| # | Notebook | Para qué | Abrir |
|---|---|---|---|
| 01 | La **grilla del héroe** | Q-learning que se ve: un paso de la tabla, y después el trofeo | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/01_qlearning_grilla.ipynb) |
| 02 | Teoría y **métricas** | MDP, Q-learning vs SARSA, semillas, IC95%, AUC, regret, evaluación greedy | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/02_teoria_y_metricas_rl.ipynb) |
| 03 | **Técnicas** resueltas | estado, memoria, Q inicial, Monte Carlo vs TD, offline, robustez | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/03_tecnicas_resueltas.ipynb) |
| 04 | **Ejercicios** con autocomprobación | retorno, bandidos (ε-greedy y UCB), Bellman, programación dinámica, bugs, significancia | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/04_ejercicios_resueltos.ipynb) |
| 05 | **Desafío** del salmón | trabajo en grupo con el código de grupo | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/05_desafio_salmonicultura.ipynb) |

| Quién | Qué |
|---|---|
| En clase, se muestra | 01 (el camino del héroe), 02 (métricas) y 03 (las seis técnicas, con el resultado en pantalla) |
| Tarea, lo resuelven | los ejercicios en blanco del 01 y el notebook 04 |
| Trabajo, lo resuelven | el notebook 05, secciones A–F. El único ejemplo incluido es el agente que cosecha el día 0 y **no** sirve. La solución no está en ese notebook |

Los bandidos multi-brazo (exploración contra explotación, ε-greedy, UCB, regret) están en el ejercicio 2 del notebook 04.

## Unidad B — cuando la tabla no alcanza: búsqueda evolutiva

| # | Notebook | Para qué | Abrir |
|---|---|---|---|
| 06 | **Algoritmo genético** | bits, mochila y una ruta del héroe sin tabla Q | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/06_algoritmo_genetico.ipynb) |
| 07 | **Programación genética** | la política puede ser una expresión, no una tabla | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/07_programacion_genetica.ipynb) |
| 08 | **Neuroevolución** | los pesos de una red se buscan, no se retropropagan. XOR en clase | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/08_neuroevolucion.ipynb) |

Orden: **06 → 07 → 08**. En cada uno se muestra un ejemplo (bits y ruta, la expresión 459, el XOR) y queda un ejercicio en blanco. El 06 vuelve a la grilla del 01: el genético llega al trofeo y a menudo gasta pasos de más; Q-learning se había quedado con el camino corto (retorno 997).

La unidad B adapta la secuencia práctica del diplomado de Alexandre Bergel (Universidad de Chile, 2025). El código de esta carpeta está reescrito para esta clase y no usa Gymnasium ni NEAT, así que corre en el mismo Jupyter del resto del curso.

## Juegos clásicos — para mostrar

No son tarea y no reemplazan el notebook 05. Son el mismo Q-learning de la grilla, en tres juegos de Gymnasium. La primera celda instala Gymnasium si falta.

| # | Notebook | Para qué | Abrir |
|---|---|---|---|
| 09 | **Lago congelado** | La cuenta de un paso, como el trofeo, y después el hielo que resbala | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/09_lago_congelado.ipynb) |
| 10 | **El taxi** | 500 estados, −1 por paso y +20 al dejar al pasajero | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/10_taxi.ipynb) |
| 11 | **El péndulo** | El estado continuo se corta en cajas. Ahí se ve el límite de la tabla | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/11_cartpole.ipynb) |

Orden para proyectarlos: **09 → 10 → 11**. El 09 repite la cuenta a mano del 01 (la meta deja 0,800 y el paso anterior, 0,608). El 10 es el mismo ciclo con un tablero en texto. El 11 corta el ángulo en tramos, que es la agregación de estado del notebook 03, y deja planteado el límite que resuelve la Unidad C.

## Unidad C — aproximación de funciones y RL profundo

Los tres notebooks trabajan sobre el mismo CartPole del 11, así que los resultados se pueden comparar. Todo está escrito con numpy en `rl_profundo.py`: no hace falta PyTorch ni GPU, y cada entrenamiento tarda menos de un minuto en Colab.

| # | Notebook | Para qué | Abrir |
|---|---|---|---|
| 12 | **Aproximación lineal** | La tabla como caso particular de $\hat v = \mathbf{w}^\top \mathbf{x}(s)$. TD(0) semi-gradiente con respuesta conocida, y SARSA con teselas: 1 teselado (las cajas del 11) contra 8 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/12_aproximacion_lineal.ipynb) |
| 13 | **DQN** | Q-learning con una red: memoria de repetición, red objetivo, Huber. Tres semillas y por qué se cae | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/13_dqn.ipynb) |
| 14 | **REINFORCE** | La política se aprende directo, con gradiente. Con y sin línea base | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Giocrisrai/aprendizaje-refuerzo-duoc/blob/main/notebooks/14_reinforce.ipynb) |

Orden: **12 → 13 → 14**. Cada uno se muestra en clase y deja dos ejercicios en blanco con su celda Comprobar: el paso de TD lineal y el error TD con teselas (12), el objetivo de DQN y el calendario de ε (13), los retornos $G_t$ y el gradiente de $\ln \pi$ (14). El 13 cierra con tres preguntas abiertas para experimentar.

## Cómo usarlo

**En Colab:** clic en el botón, luego *Entorno de ejecución → Ejecutar todas*.

- En los notebooks 01 a 08 y 12 a 14, la primera celda clona este repositorio. Con eso llegan los módulos (`grilla.py`, `rl_utils.py`, `salmon_env.py`, `evolucion.py`, `rl_profundo.py`) y la carpeta `data/`, y después se instala `requirements.txt` (numpy, pandas, matplotlib y Gymnasium).
- Los notebooks 09, 10 y 11 instalan lo que les falta por su cuenta, así que el juego abre aunque no se haya clonado el resto.
- No hay que subir un zip ni ningún archivo suelto. Para guardar cambios, *Archivo → Guardar una copia en Drive*.
- En Colab los archivos generados (bitácora, entrega) se borran al cerrar la sesión. El notebook 05 tiene una celda que los empaqueta y descarga.

**En el computador, con [uv](https://docs.astral.sh/uv/)** (Python 3.11.5 o más nuevo):
```bash
git clone https://github.com/Giocrisrai/aprendizaje-refuerzo-duoc.git
cd aprendizaje-refuerzo-duoc
uv sync --group dev
uv run jupyter notebook notebooks/
```

`uv sync` crea `.venv` e instala numpy, pandas, matplotlib y Gymnasium. `--group dev` agrega pytest, Jupyter y nbclient, que en Colab no hacen falta.

Sin uv, desde la carpeta `notebooks/`: `pip install -r ../requirements.txt`.

**Con Docker:**

Solo necesitas [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, macOS
o Linux) y esta carpeta en tu computador. No hay que instalar Python.

```bash
docker compose up --build
```

Abre en el navegador el enlace que empieza con `http://127.0.0.1:8888/lab?token=` que aparece en
la terminal. Lo que guardes queda en tu carpeta. Para terminar, Ctrl+C. Para las pruebas:

```bash
docker compose run --rm curso pytest
```

Si el puerto 8888 está ocupado, define `PUERTO=8889` antes del comando (en PowerShell,
`$env:PUERTO=8889`) y cambia también el número en el enlace. JupyterLab solo acepta conexiones de tu computador y pide
el token: no lo desactives.

## Pruebas y verificación

```bash
uv run pytest                                   # módulos: grilla, mochila, 459, XOR, Cliff Walking, salmón y la Unidad C
uvx ruff check .                                # estilo y errores comunes, también dentro de los notebooks
uv run python scripts/ejecutar_notebooks.py     # ejecuta los 14 notebooks de principio a fin
uv run python scripts/ejecutar_notebooks.py 12  # solo los que empiezan con 12
```

`pytest` no entrena el desafío ni los juegos; revisa las cuentas (por ejemplo, los gradientes de la red de `rl_profundo.py` contra derivadas numéricas). El script de notebooks no modifica los archivos salvo que se le pase `--guardar`.

Cada cambio en `main` y cada pull request corre lo mismo en GitHub Actions (`.github/workflows/verificar.yml`). Ahí se define `RL_CURSO_RAPIDO=1`, que acorta los entrenamientos de la Unidad C para que la verificación termine pronto. En clase y en Colab esa variable no existe y los notebooks entrenan completo.

## Dónde está cada idea

| Si se traban en | Vuelvan a |
|---|---|
| Estado, acción, recompensa, la tabla Q, α, γ y ε | Notebook 01. Ahí la cuenta sale con números: 500, 237 y 750 |
| Entrenamiento distinto de la política greedy, semillas, IC95% | Notebook 02 |
| Estado grande, memoria, Q en cero, Monte Carlo, datos de otro centro | Notebook 03 |
| Exploración contra explotación en su forma más simple (bandidos) | Notebook 04, ejercicio 2 |
| Practicar la cuenta antes de medir | Notebook 04 |
| El centro de salmón | Notebook 05. Cada sección apunta a la clase donde eso ya se vio |
| Otra forma de buscar la misma ruta del héroe | Notebooks 06, 07 y 08 |
| Ver el mismo ciclo en un juego | Notebooks 09, 10 y 11. No reemplazan el 05 |
| Rasgos, pesos, semi-gradiente, teselas | Notebook 12 |
| Redes neuronales para Q, memoria de repetición, red objetivo | Notebook 13 |
| Aprender la política directamente, línea base | Notebook 14 |

| Palabra | En esta clase quiere decir |
|---|---|
| Retorno | La suma de las recompensas de un episodio. En la grilla, el camino corto suma 997. Con descuento: $G_t = R_{t+1} + \gamma R_{t+2} + \dots$ |
| Q(casilla, acción) | Lo que se espera sumar si se toma esa acción y después se juega bien. No es la recompensa del paso |
| α | Cuánto se acerca la celda al objetivo nuevo. En la grilla vale 0,5: se queda a mitad de camino |
| γ | Cuánto vale el futuro. En la grilla vale 0,95: cada paso de distancia le quita un 5% |
| ε | Probabilidad de actuar al azar mientras se entrena. La política que se entrega va con ε = 0 |
| Greedy | Sin azar: la acción de mayor Q |
| Terminal y truncado | Terminal: el episodio se acabó de verdad y el futuro vale 0. Truncado: se cortó por tiempo; el estado siguiente existe |
| Rasgos $\mathbf{x}(s)$ | Números que describen el estado. Con pesos $\mathbf{w}$, el valor aproximado es $\mathbf{w}^\top \mathbf{x}(s)$ |
| Política $\pi(a \mid s)$ | Probabilidad de elegir la acción $a$ en el estado $s$ |

## Archivos
```
notebooks/
  01_qlearning_grilla.ipynb        Unidad A · la clase que se proyecta primero
  02_teoria_y_metricas_rl.ipynb    Cliff Walking, Q-learning y SARSA, cómo se reporta
  03_tecnicas_resueltas.ipynb      las seis técnicas, con el resultado en pantalla
  04_ejercicios_resueltos.ipynb    tarea, con celda Comprobar
  05_desafio_salmonicultura.ipynb  trabajo en grupo
  06_algoritmo_genetico.ipynb      Unidad B
  07_programacion_genetica.ipynb
  08_neuroevolucion.ipynb
  09_lago_congelado.ipynb          juegos · FrozenLake, la misma cuenta que el trofeo
  10_taxi.ipynb                    Taxi, 500 estados, se ve el tablero
  11_cartpole.ipynb                CartPole, el estado se corta en cajas
  12_aproximacion_lineal.ipynb     Unidad C · TD semi-gradiente y teselas
  13_dqn.ipynb                     DQN en numpy
  14_reinforce.ipynb               REINFORCE con línea base
  grilla.py                        el mapa del héroe. Lo usan el 01 y el 06
  rl_utils.py                      Cliff Walking, inventario, camioneta, agentes y métricas. Lo usan el 02, el 03 y el 04
  salmon_env.py                    el simulador del centro. Lo usa el 05
  evolucion.py                     genético, programación genética y neuroevolución. Lo usan el 06, el 07 y el 08
  rl_profundo.py                   rasgos, teselas, red densa, Adam, memoria de repetición, REINFORCE. Lo usan el 12, el 13 y el 14
data/                              corridas ya hechas de Cliff Walking, inventario y operador
scripts/ejecutar_notebooks.py      ejecuta los notebooks y avisa si una celda falla
tests/                             pytest. No entrena el desafío
video/                             genera el video explicativo (en inglés) con entrenamientos reales
.github/workflows/verificar.yml    ruff, pytest y los 14 notebooks en cada cambio
```

## Fuentes y videos

**Libro base (gratis)**
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2ª ed. [PDF](http://incompleteideas.net/book/the-book-2nd.html). Bandidos en el capítulo 2. Cliff Walking es el ejemplo 6.6; Q-learning y SARSA están en el capítulo 6. La Unidad C sigue los capítulos 9 y 10 (aproximación de funciones), la sección 11.3 (la tríada mortal) y el capítulo 13 (gradiente de política).

**Para llegar a clase**
- [StatQuest — Reinforcement Learning: Essential Concepts](https://www.youtube.com/watch?v=Z-T0iJEXiwM) (18 min, inglés con subtítulos).
- [Q-Learning Explained, Serrano.Academy](https://www.youtube.com/watch?v=qhRNvCVVJaA).
- En español: [Codificando Bits, nivel básico](https://codificandobits.com/curso/aprendizaje-por-refuerzo-nivel-basico/) y, para SARSA, Q-learning y Monte Carlo, el [nivel intermedio](https://codificandobits.com/curso/aprendizaje-por-refuerzo-nivel-intermedio/).

**Curso universitario**
- David Silver: [clase 2, MDP](https://www.youtube.com/watch?v=lfHX2hHRMVQ) · [clase 4, Monte Carlo](https://www.youtube.com/watch?v=PnHCvfgC_ZA) · [clase 5, Q-learning y SARSA](https://www.youtube.com/watch?v=0g4j2k_Ggc4).

**El mismo ciclo, en el curso de Hugging Face** (inglés). El notebook 01 lo recorre en español con la grilla, sin Gymnasium. El notebook 09 es ese lago, ya resuelto y con la cuenta de un paso.
- [Unidad 1, el ciclo estado–acción–recompensa](https://huggingface.co/learn/deep-rl-course/unit1/rl-framework).
- [Unidad 2, Q-learning y la tabla](https://huggingface.co/learn/deep-rl-course/unit2/q-learning).
- [Práctica en FrozenLake](https://huggingface.co/learn/deep-rl-course/unit2/hands-on): ahí programan el bucle. Aquí el bucle ya está escrito: la cuenta de un paso está en el notebook 01 y, con el lago, en el 09.
- Para la Unidad C: [unidad 3, Deep Q-Learning](https://huggingface.co/learn/deep-rl-course/unit3/introduction) y [unidad 4, gradiente de política](https://huggingface.co/learn/deep-rl-course/unit4/introduction).

**Unidad C, artículos de origen**
- Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236). DQN.
- Williams (1992), *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, Machine Learning 8. REINFORCE.
- OpenAI Spinning Up, [introducción al gradiente de política](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) (inglés).

**Para citar en un informe**
- Henderson et al. (2018), [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560).
- Agarwal et al. (2021), [Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264).
- Levine et al. (2020), [Offline RL: Tutorial, Review, and Perspectives](https://arxiv.org/abs/2005.01643).

## Licencia

© 2026 Giocrisrai Godoy Bonillo.

- Los notebooks, los textos, las figuras y los datos de `data/` van bajo **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es)**: se pueden compartir y adaptar citando al autor, sin uso comercial, y las adaptaciones van bajo la misma licencia. Texto completo en [`LICENSE`](LICENSE).
- El código en archivos `.py` (`notebooks/*.py`, `scripts/`, `tests/`) va además bajo **MIT**: ver [`LICENSE-CODE`](LICENSE-CODE).
- La Unidad B adapta la secuencia práctica del diplomado de Alexandre Bergel (Universidad de Chile, 2025), con código reescrito para esta clase.
