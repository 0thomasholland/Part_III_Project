"""Gaussian measures for ice thickness change and ocean dynamic topography.

Used by the poster figure scripts. Later work uses `IceSheetChange` and
`OceanDynamics` from `pyslfp_extras` instead.
"""

from math import isnan, nan

import numpy as np
import pyslfp as sl
from pygeoinf import GaussianMeasure, LinearOperator
from pyslfp import (
    FingerPrint,
    ice_projection_operator,
    ice_thickness_change_to_load_operator,
    sea_level_change_to_load_operator,
)


def ice_thickness_change_measures(
    fingerprint: FingerPrint,
    fingerprint_operator: LinearOperator,
    length_scale: float,
    ice_gmsl_target_std: float,
    net_thickness_change: float,
) -> tuple[GaussianMeasure, GaussianMeasure]:
    """-> ice_thickness_measure, ice_thickness_load_measure
    Takes a length scale for the ice thickness changes and a target GMSL std for the ice thickness changes to set the amplitude of the ocean dynamic topography measure.
    All parameters should be passed in non-dimensionalized form (already divided by fingerprint.length_scale).
    """
    initial_ice_thickness_measure = (
        fingerprint_operator.domain.heat_kernel_gaussian_measure(
            length_scale,
        )
    )
    ice_projection = sl.ice_projection_operator(
        fingerprint,
        fingerprint_operator.domain,
    )
    ice_thickness_measure = initial_ice_thickness_measure.affine_mapping(
        operator=ice_projection,
    )
    GMSL_weighting_function = (
        -fingerprint.ice_density
        * fingerprint.one_minus_ocean_function
        * fingerprint.ice_projection(value=0)
        * fingerprint.length_scale
        / (fingerprint.water_density * fingerprint.ocean_area)
    )
    GMSL_operator = sl.averaging_operator(
        fingerprint_operator.domain,
        [GMSL_weighting_function],
    )
    GMSL_measure = ice_thickness_measure.affine_mapping(
        operator=GMSL_operator,
    )
    GMSL_variance = GMSL_measure.covariance.matrix(dense=True)[0, 0]
    GMSL_std = np.sqrt(GMSL_variance)

    # Normalise the ice load thickness measure and then recompute the load measure
    ice_thickness_measure *= ice_gmsl_target_std / GMSL_std
    if net_thickness_change != 0.0:
        shift_vector = ice_thickness_measure.domain.project_function(
            lambda point: net_thickness_change,
        )
        ice_thickness_measure = ice_thickness_measure.affine_mapping(
            translation=shift_vector,
        )
    ice_thickness_measure = ice_thickness_measure.affine_mapping(
        operator=ice_projection_operator(
            fingerprint,
            fingerprint_operator.domain,
        ),
    )
    ice_load_measure = ice_thickness_measure.affine_mapping(
        operator=ice_thickness_change_to_load_operator(
            finger_print=fingerprint,
            load_space=fingerprint_operator.domain,
        ),
    )
    return ice_thickness_measure, ice_load_measure


def ocean_dynamic_topography_measures(
    fingerprint: FingerPrint = None,
    fingerprint_operator: LinearOperator = None,
    length_scale: float = 60,
    amplitude_95_range: float = nan,
    standard_deviation: float = nan,
) -> tuple[GaussianMeasure, GaussianMeasure]:
    """-> ODT_measure, ODT_load_measure
    All parameters should be passed in non-dimensionalized form (already divided by fingerprint.length_scale).
    """
    if not isnan(amplitude_95_range):
        standard_deviation = amplitude_95_range / 3.92
    elif isnan(standard_deviation):
        raise ValueError(
            "Either amplitude_95_range or standard_deviation must be provided",
        )

    _initial_odt_measure = (
        fingerprint_operator.domain.point_value_scaled_sobolev_kernel_gaussian_measure(
            order=1.5,
            scale=length_scale,
            amplitude=standard_deviation,
        )
    )
    # set the ODT to be zero mean over oceans
    _ocean_projection = sl.ocean_projection_operator(
        fingerprint,
        fingerprint_operator.domain,
    )
    _remove_ocean_average_operator = sl.remove_ocean_average_operator(
        fingerprint,
        fingerprint_operator.domain,
    )
    odt_measure = _initial_odt_measure.affine_mapping(
        operator=_remove_ocean_average_operator @ _ocean_projection,
    )
    # calculate the corresponding load measure
    odt_load_measure = odt_measure.affine_mapping(
        operator=sea_level_change_to_load_operator(
            finger_print=fingerprint,
            load_space=fingerprint_operator.domain,
        ),
    )
    return odt_measure, odt_load_measure
