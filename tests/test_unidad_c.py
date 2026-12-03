"""Pruebas de rl_profundo.py (Unidad C). Revisan las cuentas, no entrenan CartPole."""

import numpy as np
import pytest

from rl_profundo import (
    Adam,
    CaminataAleatoria,
    MemoriaRepeticion,
    RedDensa,
    Teselas,
    grad_huber,
    grad_log_softmax_lineal,
    objetivo_dqn,
    presupuesto,
    rasgos_agregacion,
    rasgos_polinomio,
    rasgos_uno_caliente,
    retornos_descontados,
    softmax,
    td0_lineal,
)


def test_valores_verdaderos_del_paseo():
    v = CaminataAleatoria(19).valores_verdaderos()
    assert np.allclose(v, np.linspace(-0.9, 0.9, 19))


def test_rasgos_uno_caliente_y_agregacion():
    x = rasgos_uno_caliente(19)
    assert x(4).sum() == 1 and x(4)[4] == 1
    g = rasgos_agregacion(19, 5)
    grupos = [int(np.argmax(g(s))) for s in range(19)]
    assert grupos[0] == 0 and grupos[-1] == 4
    assert grupos == sorted(grupos)


def test_td_lineal_con_la_recta_se_acerca_al_valor_verdadero():
    entorno = CaminataAleatoria(19)
    x = rasgos_polinomio(19, 1)
    _, errores = td0_lineal(entorno, x, 2000, alpha=0.01, seed=0)
    assert errores[-200:].mean() < 0.1
    assert errores[-200:].mean() < errores[:10].mean()


def test_teselas_una_activa_por_teselado():
    t = Teselas([-1, -1], [1, 1], cortes=4, n_teselados=8, seed=0)
    activos = t.activos([0.1, -0.3])
    assert len(activos) == 8
    assert np.all((activos >= 0) & (activos < t.n_rasgos))
    # cada teselado usa su propio bloque de índices
    assert len(set(activos // (5 * 5))) == 8
    # dos estados cercanos comparten casi todas sus teselas; dos lejanos, ninguna
    cerca = len(set(activos) & set(t.activos([0.12, -0.3])))
    lejos = len(set(activos) & set(t.activos([0.9, 0.9])))
    assert cerca >= 6 and lejos == 0


def test_red_densa_gradiente_coincide_con_diferencias_finitas():
    red = RedDensa((3, 5, 2), seed=1)
    X = np.random.default_rng(0).normal(size=(4, 3))
    pesos_salida = np.random.default_rng(1).normal(size=(4, 2))

    def perdida():
        return float((red(X) * pesos_salida).sum())

    _, act = red.adelante(X)
    grads = red.atras(act, pesos_salida)
    h = 1e-6
    for p, g in zip(red.parametros, grads):
        for idx in [(0,) * p.ndim, tuple(s - 1 for s in p.shape)]:
            original = p[idx]
            p[idx] = original + h
            mas = perdida()
            p[idx] = original - h
            menos = perdida()
            p[idx] = original
            assert np.isclose(g[idx], (mas - menos) / (2 * h), atol=1e-5)


def test_adam_minimiza_una_parabola():
    w = np.array([5.0, -3.0])
    opt = Adam([w], lr=0.1)
    for _ in range(500):
        opt.paso([2 * w])
    assert np.allclose(w, 0, atol=1e-2)


def test_copia_de_la_red_es_independiente():
    red = RedDensa((2, 3, 1), seed=0)
    copia = red.copia()
    red.parametros[0] += 1.0
    assert not np.allclose(red.parametros[0], copia.parametros[0])
    copia.cargar(red)
    assert np.allclose(red.parametros[0], copia.parametros[0])


def test_objetivo_dqn_no_suma_futuro_en_terminal():
    y = objetivo_dqn(np.array([1.0, 1.0]), np.array([[2.0, 3.0], [2.0, 3.0]]), np.array([0.0, 1.0]), 0.5)
    assert np.allclose(y, [2.5, 1.0])


def test_huber_recorta_el_gradiente():
    assert np.allclose(grad_huber(np.array([-3.0, 0.2, 5.0])), [-1.0, 0.2, 1.0])


def test_memoria_circular():
    m = MemoriaRepeticion(3, 1, seed=0)
    for k in range(5):
        m.guardar([k], 0, float(k), [k + 1], False)
    assert len(m) == 3
    assert sorted(m.R.tolist()) == [2.0, 3.0, 4.0]
    S, A, R, S2, T = m.muestra(10)
    assert S.shape == (10, 1) and set(R.tolist()) <= {2.0, 3.0, 4.0}


def test_retornos_descontados():
    assert np.allclose(retornos_descontados([1, 1, 1], 0.9), [2.71, 1.9, 1.0])
    assert np.allclose(retornos_descontados([0, 0, 1], 1.0), [1, 1, 1])


def test_grad_log_softmax_lineal_coincide_con_diferencias_finitas():
    rng = np.random.default_rng(3)
    theta, x = rng.normal(size=(4, 3)), rng.normal(size=4)
    g = grad_log_softmax_lineal(theta, x, 2)
    h = 1e-6
    for i in range(4):
        for j in range(3):
            mas, menos = theta.copy(), theta.copy()
            mas[i, j] += h
            menos[i, j] -= h
            num = (np.log(softmax(x @ mas)[2]) - np.log(softmax(x @ menos)[2])) / (2 * h)
            assert np.isclose(g[i, j], num, atol=1e-6)


@pytest.mark.parametrize("valor, esperado", [("1", 5), ("", 50), ("0", 50)])
def test_presupuesto_modo_rapido(monkeypatch, valor, esperado):
    monkeypatch.setenv("RL_CURSO_RAPIDO", valor)
    assert presupuesto(50, 5) == esperado
