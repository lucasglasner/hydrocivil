"""
Geomorphological parameters of a basin: outlet, terrain exposure and concentration time formulas.
"""

import numpy as np
import pandas as pd
import warnings
import xarray as xr
from shapely.geometry import Point
from typing import Any

from .gis.raster import rasterize
from .loss.scs import SCS_MaximumRetention


def basin_outlet(basin, dem):
    """
    This function computes the basin outlet point defined as the
    point of minimum elevation along the basin boundary.

    Args:
      basin (geopandas.GeoDataFrame): basin polygon
      dem (xarray.DataArray): Digital elevation model

    Returns:
      outlet_point (shapely.geometry.Point): Snapped outlet point on boundary.
    """
    basin_boundary = basin.boundary
    mask = rasterize(basin_boundary, dem)
    dem_boundary = dem.where(mask)
    outlet_point = dem_boundary.isel(**dem_boundary.argmin(['y', 'x']))
    x, y, z = outlet_point.x.item(), outlet_point.y.item(), outlet_point.item()
    distance = basin_boundary.project(Point(x, y, z))
    outlet_point = basin_boundary.interpolate(distance).iloc[0]
    return outlet_point


def terrain_exposure(aspect: xr.DataArray,
                     direction_ranges={'N_exposure': (337.5, 22.5),
                                       'S_exposure': (157.5, 202.5),
                                       'E_exposure': (67.5, 112.5),
                                       'W_exposure': (247.5, 292.5),
                                       'NE_exposure': (22.5, 67.5),
                                       'SE_exposure': (112.5, 157.5),
                                       'SW_exposure': (202.5, 247.5),
                                       'NW_exposure': (292.5, 337.5)},
                     **kwargs) -> pd.DataFrame:
    """
    Compute terrain exposure from an aspect raster.

    Calculates the percentage of the raster area that faces each of the 
    eight cardinal and intercardinal directions (N, S, E, W, NE, SE, SW, NW),
    based on aspect values.

    Args:
        aspect: An xarray.DataArray representing terrain aspect in degrees.
                Values should range from 0 to 360, where 0/360 = North, 
                90 = East, 180 = South, and 270 = West.
        direction_ranges: A dictionary mapping direction labels to tuples
                          defining angular ranges in degrees. Defaults to
                          standard 8-direction bins.
        **kwargs are passed to pandas.Series constructor
    """
    # Direction of exposure
    # Calculate percentages for each direction
    tot_pixels = np.size(aspect.values) - \
        np.isnan(aspect.values).sum()
    dir_perc = {}

    for direction, (min_angle, max_angle) in direction_ranges.items():
        if min_angle > max_angle:
            exposure = np.logical_or(
                (aspect.values >= min_angle) & (
                    aspect.values <= 360),
                (aspect.values >= 0) & (aspect.values <= max_angle)
            )
        else:
            exposure = (aspect.values >= min_angle) & (
                aspect.values <= max_angle)

        direction_pixels = np.sum(exposure)
        dir_perc[direction] = (direction_pixels/tot_pixels)
    dir_perc = pd.Series(dir_perc.values(),
                         index=dir_perc.keys(), **kwargs)
    return dir_perc


def tc_SCS(mriverlen: float, meanslope: float,
           cn: float, cn2: float = None, **kwargs: Any) -> float:
    """
    USA Soil Conservation Service (SCS) method.
    Valid for rural basins ¿?.

    The curve number acts here as a retardance factor of the watershed
    surface, so it corresponds to normal antecedent moisture conditions
    (AMC II), not to the moisture-adjusted value used for runoff.

    Reference:
        Part 630 National Engineering Handbook. Chapter 15. NRCS 
        United States Department of Agriculture.

    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        cn (float): Basin curve number (dimensionless)
        cn2 (float, optional): Basin curve number for AMC II. If given it is
            used instead of cn.
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    if cn2 is not None:
        cn = cn2
    mriverlen_ft = 3280.84*mriverlen
    potentialstorage_inch = SCS_MaximumRetention(cn, cfactor=1)
    slope_perc = meanslope*100
    numerator = mriverlen_ft**0.8*((potentialstorage_inch+1) ** 0.7)
    denominator = 1140*slope_perc**0.5
    Tc = numerator/denominator*60  # 60 minutes = 1 hour
    return Tc


def tc_SCSsheet(mriverlen: float, meanslope: float, roughness: float,
                precipitation: float, **kwargs: Any) -> float:
    """
    SCS sheet flow method.
    Reference:
        Part 630 National Engineering Handbook. Chapter 15. NRCS
    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        roughness (float): Roughness coefficient (dimensionless)
        precipitation (float): 2-year Precipitation (mm)
        **kwargs do nothing
    Returns:
        Tc (float): Concentration time (minutes)
    """
    Tc = 22.91 * roughness ** 0.8 * precipitation ** -0.5
    Tc = Tc * mriverlen ** 0.8 * meanslope ** -0.4
    return Tc


def tc_kirpich(mriverlen: float, meanslope: float,
               **kwargs: Any) -> float:
    """
    Kirpich equation method.
    Valid for small and rural basins ¿?.

    Reference:
        ???

    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    Tc = 3.97*(mriverlen ** 0.77)*(meanslope ** -0.385)
    return Tc


def tc_giandotti(mriverlen: float, hmean: float,
                 hmin: float, area: float,
                 validate: bool = True,
                 **kwargs: Any) -> float:
    """
    Giandotti equation method.
    Valid for small basins with high slope ¿?. 

    Reference:
        Volumen 3, Manual de Carreteras 1995. Tabla 3.702.501A
        Giandotti, M., 1934. Previsione delle piene e delle magre dei corsi
            d’acqua. Istituto Poligrafico dello Stato, 8, 107–117.

    Args:
        mriverlen (float): Main river length in (km)
        hmean (float): Basin mean height (meters)
        hmin (float): Basin minimum height (meters)
        area (float): Basin area (km2)
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    a = (4*area**0.5+1.5*mriverlen)
    b = (0.8*(hmean-hmin)**0.5)
    Tc = a/b

    if (Tc >= mriverlen/5.4) and (Tc <= mriverlen/3.6):
        return Tc*60
    else:
        if validate:
            text = "Giandotti: The condition 'L/3.6 >= Tc >= L/5.4' was not met!"
            warnings.warn(text)
            return np.nan
        else:
            return Tc*60


def tc_california(mriverlen: float, hmax: float,
                  hmin: float, **kwargs: Any) -> float:
    """
    California Culverts Practice (1942) equation.
    Valid for mountain basins ¿?.

    Reference: 
        ???

    Args:
        mriverlen (float): Main river length in (km)
        hmax (float): Basin maximum height (m)
        hmin (float): Basin minimum height (m)
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)

    """
    deltaheights = hmax-hmin
    Tc = 57*(mriverlen**3/deltaheights)**0.385
    return Tc


def tc_spain(mriverlen: float, meanslope: float,
             **kwargs: Any) -> float:
    """
    Equation of Spanish/Spain regulation.

    Reference:
        ???

    Args:
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
        **kwargs do nothing

    Returns:
        Tc (float): Concentration time (minutes)
    """
    Tc = 18*(mriverlen**0.76)/((meanslope)**0.19)
    return Tc


def tc_bransbywilliams(area: float,
                       mriverlen: float,
                       meanslope: float) -> float:
    """
    Calculates the concentration time (Tc) using the Bransby Williams formula.

    Args:
        area (float): Drainage area in (km2).
        mriverlen (float): Main river length in (km)
        meanslope (float): Mean slope in m/m
    Returns:
        Tc (float): Concentration time (minutes).
    """
    Tc = 14.46 * (mriverlen) / (meanslope ** 0.2) / (area ** 0.1)
    return Tc


def tc_morgalilinsley(mriverlen: float, meanslope: float,
                      roughness: float, precipitation_rate: float,
                      **kwargs: Any) -> float:
    """
    Linsley-Morgali equation method. Kinematic wave method ¿?.  

    Reference:
        ???
    """
    a = (mriverlen * roughness) ** 0.6
    b = (precipitation_rate ** 0.4) * (meanslope ** 0.3)
    Tc = 420 * a / b
    return Tc


@np.vectorize
def concentration_time(method: str, **kwargs: Any) -> float:
    """
    General function for computing the concentration time with different
    formulas. This version supports both scalar and vectorized inputs.

    Args:
        method (str): Concentration time formula:
            Options:
                California, Giandotti, Kirpich, SCS, Spain, BransbyWilliams,
                MorgaliLinsley
        **kwargs are given to the respective concentration time formula

    Raises:
        ValueError: If user asks for an unknown method

    Returns:
        (float): Concentration time (minutes)
    """
    methods = {
        'California': tc_california,
        'Giandotti': tc_giandotti,
        'Kirpich': tc_kirpich,
        'SCS': tc_SCS,
        'Spain': tc_spain,
        'BransbyWilliams': tc_bransbywilliams,
        'MorgaliLinsley': tc_morgalilinsley
    }

    if method not in methods:
        raise ValueError(f'"{method}": Unknown tc method!')

    return methods[method](**kwargs)
