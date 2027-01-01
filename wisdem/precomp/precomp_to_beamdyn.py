import wisdem.commonse.cnumpy as np

# --------------------------------------------------------------------------------}
# --- Tools to roto-translate 6x6 stiffness and mass matrix
# --- All of them also take arrays with a value for each station, and return arrays (stations, 6, 6)
# --------------------------------------------------------------------------------{
def _matrices(entries):
    """Matrix from nested lists of numbers or arrays, with rows and columns as the last dimensions"""
    values = np.broadcast_arrays(*(v for row in entries for v in row))
    return np.stack(values, axis=-1).reshape(values[0].shape + (len(entries), -1))


def _congruence(T, M):
    return np.swapaxes(T, -1, -2) @ M @ T


class TransformCrossSectionMatrix(object):

    def CrossSectionTranslationMatrix(self, x, y):
        T = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)) + (6, 6), dtype=np.result_type(x, y, float))
        T[..., np.arange(6), np.arange(6)] = 1.0
        T[..., 0, 5] = y
        T[..., 1, 5] = -x
        T[..., 2, 3] = -y
        T[..., 2, 4] = x
        return T

    def CrossSectionRotationMatrix(self, alpha):
        c=np.cos(alpha)
        s=np.sin(alpha)
        R = np.zeros(np.shape(alpha) + (6, 6), dtype=np.result_type(alpha, float))
        for k in (0, 3):
            R[..., k, k] = R[..., k + 1, k + 1] = c
            R[..., k, k + 1] = s
            R[..., k + 1, k] = -s
            R[..., k + 2, k + 2] = 1.0
        return R

    def CrossSectionRotoTranslationMatrix(self, M1, x, y, alpha):
        # Rotation
        R = self.CrossSectionRotationMatrix(alpha)
        M2 = _congruence(R, M1)
        # Translation
        T = self.CrossSectionTranslationMatrix(x, y)
        M3 = _congruence(T, M2)
        return M3

def _shear_axis(K, GJ, x, y, sign):
    """Add torsion and, with a sign, the moments of the shear forces that act at x, y"""
    kx, ky = K[..., 0, 0], K[..., 1, 1]
    zero = 0. * GJ
    c05, c15, c55 = -sign * y * kx, sign * x * ky, GJ + sign * (kx * y**2 + ky * x**2)
    return K + _matrices([
        [zero, zero, zero, zero, zero, c05],
        [zero, zero, zero, zero, zero, c15],
        [zero, zero, zero, zero, zero, zero],
        [zero, zero, zero, zero, zero, zero],
        [zero, zero, zero, zero, zero, zero],
        [c05,  c15,  zero, zero, zero, c55],
    ])

def pc2bd_K(EA, EIxx, EIyy, EIxy, EA_EIxx, EA_EIyy, EIxx_GJ, EIyy_GJ, EA_GJ, GJ, rhoJ, edge_iner, flap_iner, x_tc, y_tc, kxs = 1., kys = 0.6,
            GJ_cells=None, x_shear=None, y_shear=None):
    """
    Given PreComp cross-sectional stiffness inputs, 
    returns 6x6 stiffness matrix at the x=0 y=0
    PreComp defines its outputs with respect to the xe and ye axes,
    which are centered at the elastic center and are rotated by the aerodynamic twist
    The function builds the 6x6 matrix and the elastic center and
    translates it to the origin
    Notes:
        - xe and ye are NOT the principal axes (we have xy cross terms)
        - in the PreComp manual there seems to be some confusion between shear 
          and tension centers. The latter should be the elastic center, but 
          PreComp indicates the former as the elastic center. 
          Nonetheless, the two centers are very close to each other
        - PreComp does not estimate shear terms. These are here estimated
    INPUTS:
        - EA: axial stiffness
        - EIxx: edge stiffness
        - EIyy: flap stiffness
        - EIxy: edge-flap cross term, the integral of E x y with x toward the
          suction side and y toward the trailing edge. The strain from the
          curvatures is kx y - ky x, so that the matrix contains -EIxy
        - EA_EIxx: axial-edge cross term
        - EA_EIyy: axial-flap cross term
        - EIxx_GJ: edge-torsion cross term
        - EIyy_GJ: flap-torsion cross term
        - EA_GJ: axial-torsion cross-term
        - GJ: torsional stiffness
        - rhoJ: polar moment of inertia, used to estimate shear stiffness terms
        - A: cross sectional area, used to estimate shear stiffness terms
        - x_tc: x coordinate of tension (elastic) center
        - y_tc: y coordinate of tension (elastic) center
        - kxs: stiffness shear along x (default = 1.)
        - kys: stiffness shear along y (default = 0.6)
        - GJ_cells, x_shear, y_shear: torsional stiffness about the shear center
          and coordinates of the shear center from precomp/shear_flow.py. Without
          them the shear center is at the tension center and GJ is from PreComp
    """
    G_est = GJ / rhoJ
    E_est_xx = EIxx / edge_iner
    E_est_yy = EIyy / flap_iner
    A_est_xx = EA / E_est_xx
    A_est_yy = EA / E_est_yy
    
    # Stiffness matrix built at the elastic center by PreComp. 
    # Note that shear terms A_est_xx and A_est_yy are flipped 
    # as they match better with the real values from ANBA
    K_sc = _matrices([
        [G_est*A_est_yy  , 0.          , 0.      , 0.      , 0.      , 0.     ],
        [0.           , G_est*A_est_xx , 0.      , 0.      , 0.      , 0.     ],
        [0.           , 0.              , EA      , EA_EIxx , EA_EIyy , EA_GJ  ],
        [0.           , 0.              , EA_EIxx , EIxx    , -EIxy   , EIxx_GJ],
        [0.           , 0.              , EA_EIyy , -EIxy   , EIyy    , EIyy_GJ],
        [0.           , 0.              , EA_GJ   , EIxx_GJ , EIyy_GJ , GJ     ],
    ])
    
    # Translate matrix back to origin
    transform = TransformCrossSectionMatrix()
    T = transform.CrossSectionTranslationMatrix(-x_tc, -y_tc)
    K_ref = _congruence(T, K_sc) 

    if GJ_cells is not None:
        # Move the shear forces from the elastic center to the shear center
        K_ref = _shear_axis(K_ref, -K_sc[..., 5, 5], x_tc, y_tc, -1.0)
        K_ref = _shear_axis(K_ref, GJ_cells, x_shear, y_shear, 1.0)

    return K_ref

def corrected_K(EA, EIxx, EIyy, EIxy, EA_EIxx, EA_EIyy, EIxx_GJ, EIyy_GJ, EA_GJ, GJ, x_tc, y_tc, x_sc, y_sc, GA_flap, GA_edge,
                GA_flap_edge):
    """
    6x6 stiffness matrix at the x=0 y=0 from the corrected section properties,
    see precomp/corrections.py.  The axial and bending stiffnesses and the
    couplings are about the tension center, the torsional stiffness is that
    about the shear center, where the shear forces act
    INPUTS: see pc2bd_K, and
        - x_sc, y_sc: coordinates of the shear center
        - GA_flap, GA_edge: shear stiffness along x and y
        - GA_flap_edge: coupling of both
    """
    zero = 0. * EA
    K_tc = _matrices([
        [zero, zero, zero    , zero    , zero    , zero   ],
        [zero, zero, zero    , zero    , zero    , zero   ],
        [zero, zero, EA      , EA_EIxx , EA_EIyy , EA_GJ  ],
        [zero, zero, EA_EIxx , EIxx    , -EIxy   , EIxx_GJ],
        [zero, zero, EA_EIyy , -EIxy   , EIyy    , EIyy_GJ],
        [zero, zero, EA_GJ   , EIxx_GJ , EIyy_GJ , zero   ],
    ])
    K_sc = _matrices([
        [GA_flap     , GA_flap_edge, zero, zero, zero, zero],
        [GA_flap_edge, GA_edge     , zero, zero, zero, zero],
        [zero        , zero        , zero, zero, zero, zero],
        [zero        , zero        , zero, zero, zero, zero],
        [zero        , zero        , zero, zero, zero, zero],
        [zero        , zero        , zero, zero, zero, GJ  ],
    ])
    move = TransformCrossSectionMatrix().CrossSectionTranslationMatrix
    return _congruence(move(-x_tc, -y_tc), K_tc) + _congruence(move(-x_sc, -y_sc), K_sc)

def pc2bd_I(rhoA, edge_iner, flap_iner, rhoJ, x_cg, y_cg, Tw_iner, aero_twist):
    """
    Given PreComp cross-sectional inertia inputs, 
    returns 6x6 inertia matrix at the x=0 y=0
    PreComp defines its outputs with respect to the principal 
    inertia axes xg and yg, which are centered at the center of mass
    The function builds the 6x6 matrix at the cg and 
    rototranslates it to the ref axis (chord aligned)
    INPUTS:
        - rhoA: unit mass
        - edge_iner: edgewise mass moment of inertia
        - flap_iner: flapwise mass moment of inertia
        - rhoJ: polar moment of inertia
        - x_cg: x coordinate of mass center
        - y_cg: y coordinate of mass center      
        - Tw_iner: Orientation of the section 
                   principal inertia axes with respect 
                   the blade reference plane (rad)
        - aero_twist: aerodynamic twist (rad)
    """
    
    # Inertia matrix built at the mass center by PreComp

    I_cg = _matrices([
        [rhoA , 0.   , 0.   , 0.        , 0.        , 0. ],
        [0.   , rhoA , 0.   , 0.        , 0.        , 0. ],
        [0.   , 0.   , rhoA , 0.        , 0.        , 0. ],
        [0.   , 0.   , 0.   , edge_iner , 0.        , 0. ],
        [0.   , 0.   , 0.   , 0.        , flap_iner , 0. ],
        [0.   , 0.   , 0.   , 0.        , 0.        , rhoJ ],
    ])
    
    transform = TransformCrossSectionMatrix()
    I_ref = transform.CrossSectionRotoTranslationMatrix(
        I_cg, 
        -x_cg, 
        -y_cg, 
        aero_twist - Tw_iner,
        )
    
    # Zero out some terms that must be exactly zero in BeamDyn
    I_ref[..., 0, 1] = 0.
    I_ref[..., 0, 2] = 0.
    I_ref[..., 1, 0] = 0.
    I_ref[..., 1, 2] = 0.
    I_ref[..., 2, 0] = 0.
    I_ref[..., 2, 1] = 0.

    return I_ref