import casadi as ca
import numpy as np


# --------------------------------------------------------------------------- #
# Constraint helpers (replace cto.constraints for CasADi)
# These mirror cto/constraints.py (verified against the original source).
# --------------------------------------------------------------------------- #
def friction_cone(opti: ca.Opti, f_local, mu):
    """Friction pyramid, identical to cto.constraints.friction_cone:
    f_z >= 0, |f_x| <= mu f_z, |f_y| <= mu f_z   (all linear => the problems are QPs)."""
    # This only deals with force friction cone, not torque moment cone
    # https://scaron.info/robotics/friction-cones.html
    fx, fy, fz = f_local[0], f_local[1], f_local[2]
    opti.subject_to(fz >= 0)
    opti.subject_to(fx - mu * fz <= 0)
    opti.subject_to(-fx - mu * fz <= 0)
    opti.subject_to(fy - mu * fz <= 0)
    opti.subject_to(-fy - mu * fz <= 0)


def wrench_friction_cone(opti: ca.Opti, w_local, mu, X, Y):
    """Linearized 6D Contact Wrench Cone (Caron et al., ICRA 2015).
    https://scaron.info/robotics/wrench-friction-cones.html
    """
    fx, fy, fz, tx, ty, tz = [w_local[i] for i in range(6)]

    # 1. Unilateral normal force & force friction pyramid
    opti.subject_to(fz >= 0)
    opti.subject_to(ca.fabs(fx) <= mu * fz)
    opti.subject_to(ca.fabs(fy) <= mu * fz)

    # 2. Center of Pressure (CoP) bounds (roll & pitch torques)
    opti.subject_to(ca.fabs(tx) <= Y * fz)
    opti.subject_to(ca.fabs(ty) <= X * fz)

    # 3. Yaw torque bounds (linearized friction coupling)
    tau_min = -mu * (X + Y) * fz + ca.fabs(Y * fx - mu * tx) + ca.fabs(X * fy - mu * ty)
    tau_max = mu * (X + Y) * fz - ca.fabs(Y * fx + mu * tx) - ca.fabs(X * fy + mu * ty)
    opti.subject_to(tz >= tau_min)
    opti.subject_to(tz <= tau_max)


def sliding_friction(opti: ca.Opti, f_local, sliding_direction, mu):
    """f_t = -mu * f_n * d,  f_n >= 0  (Coulomb friction opposing the sliding direction)."""
    d = np.asarray(sliding_direction, dtype=float).ravel()[:2]
    # trajectory.py passes the contact-point velocity (not unit length); the original normalises it too.
    norm = np.linalg.norm(d)
    d = d / norm if norm > 0 else d
    opti.subject_to(f_local[2] >= 0)
    opti.subject_to(f_local[:2] == -mu * f_local[2] * d)


def sliding_wrench_friction_cone(opti: ca.Opti, w_local, sliding_direction, mu, X, Y):
    """6D wrench constraints for a flat patch in pure translational sliding.

    - Normal force: f_z >= 0
    - Tangential force: f_t = -mu * f_z * d (opposing unit sliding direction d)
    - CoP bounds: |tau_x| <= Y * f_z, |tau_y| <= X * f_z (prevents tipping)
    - Yaw torque: tau_z == 0 (all friction budget is used by translational slip)
    """
    fx, fy, fz, tx, ty, tz = [w_local[i] for i in range(6)]

    # 1. Normalize 2D sliding direction
    d = np.asarray(sliding_direction, dtype=float).ravel()[:2]
    norm = np.linalg.norm(d)
    d = d / norm if norm > 0 else d

    # 2. Unilateral normal force & Coulomb sliding force law
    opti.subject_to(fz >= 0)
    opti.subject_to(fx == -mu * fz * d[0])
    opti.subject_to(fy == -mu * fz * d[1])

    # 3. Center of Pressure (CoP) bounds (keeps patch flat without tipping)
    opti.subject_to(tx <= Y * fz)
    opti.subject_to(-tx <= Y * fz)
    opti.subject_to(ty <= X * fz)
    opti.subject_to(-ty <= X * fz)

    # 4. Yaw torque during pure linear sliding
    opti.subject_to(tz == 0)


def contact_surface(opti: ca.Opti, location, weights, simplices):
    """location is a convex combination of the surface vertices."""
    opti.subject_to(weights >= 0)
    opti.subject_to(ca.sum1(weights) == 1)
    opti.subject_to(location == simplices.T @ weights)
