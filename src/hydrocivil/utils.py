"""
General utilities.
"""

import numpy as np
import os
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike
from scipy.interpolate import interp1d
from typing import Any


def obj2xarray(obj: ArrayLike, **kwargs: Any) -> xr.DataArray | xr.Dataset:
    """
    This function recieves an object and transform it to an xarray object.
    Only accepts pandas series, dataframes, numpy arrays, lists, tuples, or
    array like objects.

    Args:
        obj (ArrayLike): input n-dimensional array.
        **kwargs (optional): Additional keyword arguments to pass to
            xarray.DataArray constructor

    Raises:
        RuntimeError: If input object is not a pandas series, dataframe, 
            list, tuple, int, float, xarray or numpy object.

    Returns:
        (xarray): Transformed array into an xarray style.
    """
    if isinstance(obj, np.ndarray):
        new_xarray = xr.DataArray(obj, **kwargs)
    elif isinstance(obj, pd.Series):
        return obj.to_xarray()
    elif isinstance(obj, pd.DataFrame):
        return obj.stack().to_xarray()
    elif isinstance(obj, list) or isinstance(obj, tuple):
        return obj2xarray(np.array(obj), **kwargs)
    elif isinstance(obj, int) or isinstance(obj, float):
        return obj2xarray(np.array([obj]), **kwargs)
    elif isinstance(obj, xr.DataArray) or isinstance(obj, xr.Dataset):
        new_xarray = obj
    else:
        text = 'Only ints, floats, lists, tuples, pandas, numpy or'
        text = text + f'xarray objects can be used. Got {type(obj)} instead.'
        raise RuntimeError(text)
    return new_xarray.squeeze()


def alternating_block_sort(arr: ArrayLike):
    """
    Sorts a 1D array in an alternating block pattern.

    Args:
        arr (ArrayLike): Input 1D array to be rearranged.

    Returns:
        rearranged (ArrayLike): Array with values rearranged in alternating
            block pattern, with the highest values placed near the center.
    """
    arr = np.asarray(arr).flatten()  # Ensure it's 1D
    nan_mask = np.isnan(arr)
    arr = arr[~nan_mask]

    # Sort in descending order
    arr_sorted = np.sort(arr)[::-1]

    n = arr_sorted.size
    rearranged = np.zeros_like(arr_sorted)

    # Fill the rearranged array with alternating block pattern
    for i in range(n):
        pos = n // 2 + (-1) ** i * ((i + 1) // 2)
        rearranged[pos] = arr_sorted[i]

    # Place nan values at the end
    if np.any(nan_mask):
        rearranged = np.pad(rearranged, (0, nan_mask.sum()), 'constant',
                            constant_values=np.nan)
    return rearranged


def rsquared(y_true, y_pred):
    """
    Calculate the R-squared (coefficient of determination) metric.
    R-squared measures the proportion of variance in the dependent variable
    that is predictable from the independent variable(s).

    Args:
        y_true (array-like): Actual/true values.
        y_pred (array-like): Predicted values.

    Returns:
        float: R-squared value ranging from 0 to 1 (or negative for poor fits).
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    return r2


def series2func(series: pd.Series, **kwargs) -> interp1d:
    """
    Converts a pandas Series into an interpolating function.

    Args:
        series (pd.Series): Series where index represents the independent
            variable and values the dependent variable.
        **kwargs: Additional arguments for scipy.interpolate.interp1d.

    Returns:
        interp1d: A function that interpolates or extrapolates the
            given series.
    """
    return interp1d(series.index, series.values, fill_value='extrapolate',
                    **kwargs)


def get_psep() -> str:
    """
    Return path separator for the current os

    Returns:
        (str): path separator
    """
    if os.name == 'nt':
        psep = '\\'
    else:
        psep = '/'
    return psep


def is_iterable(obj: Any) -> bool:
    """
    Simple function to check if an object
    is an iterable.

    Args:
        obj (Any): Any python class

    Returns:
        (bool): True if iterable False if not
    """
    try:
        iter(obj)
        return True
    except Exception:
        return False


def to_numeric(obj: Any) -> Any:
    """
    Simple function to transform an object to a numeric type if possible.

    Args:
        obj (Any): The object to be converted to a numeric type.

    Returns:
        (Any): The converted numeric object if conversion is possible,
            otherwise the original object.
    """
    try:
        return pd.to_numeric(obj)
    except Exception:
        return obj
