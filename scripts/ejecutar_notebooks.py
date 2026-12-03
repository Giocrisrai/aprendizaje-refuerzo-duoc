"""Ejecuta los notebooks del curso de principio a fin y avisa si alguna celda falla.

Uso, desde la raíz del repositorio:

    uv run python scripts/ejecutar_notebooks.py                 # todos
    uv run python scripts/ejecutar_notebooks.py 01 12           # solo los que empiezan así
    uv run python scripts/ejecutar_notebooks.py --guardar 12    # guarda las salidas en el .ipynb

Por defecto no modifica los archivos: ejecuta una copia en memoria.
Con la variable de entorno ``RL_CURSO_RAPIDO=1`` los notebooks largos
entrenan menos episodios (lo usa la integración continua). Lo que ve
el estudiante en Colab no cambia.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RAIZ = Path(__file__).resolve().parents[1]
CARPETA = RAIZ / "notebooks"


def _ocultar_rutas_locales(nb) -> None:
    """Las salidas guardadas no muestran la carpeta del computador donde se ejecutó."""
    for celda in nb.cells:
        for salida in celda.get("outputs", []):
            if "text" in salida:
                salida["text"] = salida["text"].replace(str(RAIZ), "/content/aprendizaje-refuerzo-duoc")


def ejecutar(ruta: Path, guardar: bool, limite: int) -> tuple[bool, float, str]:
    nb = nbformat.read(ruta, as_version=4)
    cliente = NotebookClient(
        nb,
        timeout=limite,
        kernel_name="python3",
        resources={"metadata": {"path": str(ruta.parent)}},
    )
    inicio = time.perf_counter()
    try:
        cliente.execute()
    except CellExecutionError as error:
        return False, time.perf_counter() - inicio, str(error).splitlines()[-1][:300]
    if guardar:
        _ocultar_rutas_locales(nb)
        nbformat.write(nb, ruta)
    return True, time.perf_counter() - inicio, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prefijos", nargs="*", help="p. ej. 01 09 12; vacío = todos")
    parser.add_argument("--guardar", action="store_true", help="escribe las salidas en el notebook")
    parser.add_argument("--limite", type=int, default=900, help="segundos máximos por celda")
    args = parser.parse_args()

    rutas = sorted(CARPETA.glob("[0-9][0-9]_*.ipynb"))
    if args.prefijos:
        rutas = [r for r in rutas if any(r.name.startswith(p) for p in args.prefijos)]
    if not rutas:
        print("No hay notebooks que coincidan.")
        return 1

    fallas = 0
    for ruta in rutas:
        ok, segundos, detalle = ejecutar(ruta, args.guardar, args.limite)
        marca = "ok   " if ok else "FALLA"
        print(f"{marca} {segundos:6.1f} s  {ruta.name}" + (f"\n      {detalle}" if detalle else ""), flush=True)
        fallas += not ok
    print(f"\n{len(rutas) - fallas} de {len(rutas)} notebooks sin errores.")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
