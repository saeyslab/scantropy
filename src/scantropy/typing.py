"""Types used in scantropy."""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

Matrix: TypeAlias = (
    np.ndarray[Any, np.dtype[np.floating]]
    | csr_matrix[np.floating]
    | csc_matrix[np.floating]
    | csr_array[np.floating]
    | csc_array[np.floating]
)
"""Matrix types that are supported in scantropy: a dense numpy array or a CSR/CSC sparse matrix or array."""


def _as_matrix(obj: object, name: str) -> Matrix:
    """
    Check that an object is a supported matrix and return it.

    Parameters
    ----------
    obj : object
        the object to check
    name : str
        the name of the object, used in the error message

    Returns
    -------
    Matrix
        obj itself, so the type checker knows its type

    Raises
    ------
    TypeError
        if obj isn't a numpy array or a CSR/CSC sparse matrix or array (e.g. None, a COO matrix or a dask array)
    """
    if not isinstance(obj, (np.ndarray, csr_matrix, csc_matrix, csr_array, csc_array)):
        raise TypeError(f"{name} should be a numpy array or a CSR/CSC sparse matrix or array, was {type(obj)}")
    return obj
