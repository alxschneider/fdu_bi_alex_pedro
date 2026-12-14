"""Convert a percent-format .py file (`# %%` cell markers) into a Jupyter notebook.

    python tools/py2nb.py notebooks_src/01_prepare.py notebooks/01_prepare.ipynb

`# %% [markdown]` starts a markdown cell whose lines are prefixed with `# `.
"""
import json
import sys


def convert(src, dst):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        if not lines:
            return
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    with open(src, encoding="utf-8") as fh:
        text = fh.read()
    compile(text, src, "exec")   # fail here, not minutes later on the cluster
    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        elif kind is not None:
            buf.append(line)
    flush()

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Synapse PySpark", "name": "synapse_pyspark"},
            "kernel_info": {"name": "synapse_pyspark"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    print(f"{len(cells)} cells -> {dst}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
