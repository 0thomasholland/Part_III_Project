# =============================================================================
# Factored forward operator (eq 23)
# =============================================================================
#
# The forward operator maps (ice thickness, firn thickness, ocean dynamic
# topography) to the observations. It is factored as
#
#   P_left @ F_middle @ L_right
#
# so that the expensive fingerprint F appears only once.
#
#   L_right  (4×3):  load operators + routing permutation
#   F_middle (4×4):  block_diag(F, I_odt, I_ice, I_firn)
#   P_left   (n×4):  one row per observation type
# =============================================================================

from pygeoinf import (
    BlockDiagonalLinearOperator,
    BlockLinearOperator,
)
from pyslfp import (
    sea_level_change_to_load_operator,
    sea_surface_height_operator,
)
from pyslfp.operators import grace_operator

from pyslfp_extras.altimetry import GridPoints


def _point_evaluation(points, space):
    if isinstance(points, GridPoints):
        return points.point_evaluation_operator(space)
    return space.point_evaluation_operator(points)


def build_factored_forward_operator(
    fp,
    fp_op,
    ice,
    odt,
    ssh_altimetry=None,
    ice_altimetry=None,
    tide_gauge_points=None,
    grace_observation_degree=None,
):
    """
    Build the factored joint forward operator.

    Each observation type is optional. Those given become rows of the
    operator in this order: SSH altimetry, tide gauges, ice altimetry, GRACE.

    For a low-resolution preconditioner, pass the low-resolution models with
    the coordinates of the full-resolution points (``GridPoints.coords``).

    Parameters
    ----------
    fp : FingerPrint
    fp_op : LinearOperator
        Fingerprint operator (load -> response), from
        fp.as_sobolev_linear_operator(...).
    ice : IceSheetChange
        Must have include_firn=True.
    odt : OceanDynamics
    ssh_altimetry, ice_altimetry : GridPoints or list of (lat, lon)
        Altimetry observation locations.
    tide_gauge_points : list of (lat, lon)
    grace_observation_degree : int
        Maximum spherical harmonic degree observed by GRACE.

    Returns
    -------
    forward_operator : LinearOperator
    """

    # -- Spaces --
    response_space = fp_op.codomain
    ice_space = ice.ice_thickness.domain
    firn_space = ice.firn_thickness.domain
    odt_space = odt.height_measure.domain
    middle_spaces = [
        response_space,
        odt_space,
        ice_space,
        firn_space,
    ]

    id_odt = odt_space.identity_operator()
    id_ice = ice_space.identity_operator()
    id_firn = firn_space.identity_operator()

    # == L_right (4×3) ==
    L_right = BlockLinearOperator(
        [
            [
                ice.ice_thickness_to_load_operator,
                ice.firn_thickness_to_load_operator,
                sea_level_change_to_load_operator(
                    fp, fp_op.domain
                ),
            ],
            [
                ice_space.zero_operator(codomain=odt_space),
                firn_space.zero_operator(
                    codomain=odt_space
                ),
                id_odt,
            ],
            [
                id_ice,
                firn_space.zero_operator(
                    codomain=ice_space
                ),
                odt_space.zero_operator(codomain=ice_space),
            ],
            [
                ice_space.zero_operator(
                    codomain=firn_space
                ),
                id_firn,
                odt_space.zero_operator(
                    codomain=firn_space
                ),
            ],
        ]
    )

    # == F_middle (4×4 block diagonal) ==
    F_middle = BlockDiagonalLinearOperator(
        [fp_op, id_odt, id_ice, id_firn]
    )

    # == P_left (n×4) ==
    # Columns: response, odt, ice, firn. None marks a zero block.
    rows = []
    if ssh_altimetry is not None:
        S = sea_surface_height_operator(fp, response_space)
        rows.append(
            [
                _point_evaluation(ssh_altimetry, S.codomain)
                @ S,
                _point_evaluation(ssh_altimetry, odt_space),
                None,
                None,
            ]
        )
    if tide_gauge_points is not None:
        # Point evaluation on the SLC and ODT spaces directly, because
        # pyslfp.tide_gauge_operator needs the full response space.
        slc_proj = response_space.subspace_projection(0)
        rows.append(
            [
                _point_evaluation(
                    tide_gauge_points, slc_proj.codomain
                )
                @ slc_proj,
                _point_evaluation(
                    tide_gauge_points, odt_space
                ),
                None,
                None,
            ]
        )
    if ice_altimetry is not None:
        rows.append(
            [
                None,
                None,
                _point_evaluation(ice_altimetry, ice_space),
                _point_evaluation(
                    ice_altimetry, firn_space
                ),
            ]
        )
    if grace_observation_degree is not None:
        rows.append(
            [
                grace_operator(
                    response_space, grace_observation_degree
                ),
                None,
                None,
                None,
            ]
        )
    if not rows:
        raise ValueError(
            "At least one observation type is required."
        )

    blocks = []
    for row in rows:
        obs_space = next(
            op for op in row if op is not None
        ).codomain
        blocks.append(
            [
                space.zero_operator(codomain=obs_space)
                if op is None
                else op
                for op, space in zip(
                    row, middle_spaces, strict=True
                )
            ]
        )

    return BlockLinearOperator(blocks) @ F_middle @ L_right
