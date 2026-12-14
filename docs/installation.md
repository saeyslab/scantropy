# Installation

Scantropy needs Python 3.11 or newer.

:::{note}
Scantropy is not on PyPI yet, so install it from GitHub.
:::

::::{tab-set}

:::{tab-item} pip
```bash
python -m pip install git+https://github.com/LuLeom/scantropy.git@main
```
:::

:::{tab-item} uv
```bash
uv pip install git+https://github.com/LuLeom/scantropy.git@main
```
:::

:::{tab-item} From source
```bash
git clone https://github.com/LuLeom/scantropy.git
cd scantropy
python -m pip install -e .
```
:::

::::

Check that it works:

```python
import scantropy as scan

print(scan.__all__)
```
