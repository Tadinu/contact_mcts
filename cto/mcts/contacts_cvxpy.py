from dotmap import DotMap
import cvxpy as cp
import numpy as np


def friction_cone(f_local, friction_coeff):
    constr = []
    fx, fy, fz = f_local[0], f_local[1], f_local[2]

    # unilateral force
    constr.append(fz >= 0)
    # max. friction
    constr.append(cp.abs(fx) - friction_coeff * fz <= 0)
    constr.append(cp.abs(fy) - friction_coeff * fz <= 0)

    return constr


def sliding_friction(f_local, sliding_direction, friction_coeff):
    constr = []
    sliding_direction = sliding_direction / np.linalg.norm(sliding_direction)

    constr.append(f_local[:2] == - friction_coeff * f_local[2] * sliding_direction)
    constr.append(f_local[2] >= 0)

    return constr


def contact_surface(location, location_weights, simplices, params):
    constr = []

    constr.append(location_weights >= 0)
    constr.append(cp.sum(location_weights) == 1)

    constr.append(location == cp.sum(cp.diag(location_weights) @ simplices, axis=0))
    return constr


class EnvironmentContactCvxpy:

    def __init__(self, location, orientation, params,
                 contact_type='sticking', sliding_direction=None):
        # environment contact has fixed location (in the body frame) and can have sliding friction
        dotmap = DotMap()
        constr = []
        force = cp.Variable(3)
        f_local = orientation.T @ force

        if contact_type == 'sticking':
            constr += friction_cone(f_local, params.environment_friction)
        elif contact_type == 'sliding':
            constr += sliding_friction(f_local, sliding_direction, params.environment_friction)
        self.constr = dotmap.constr = constr
        self.type = dotmap.type = "environment_" + contact_type
        self.location = dotmap.location = location
        self.force = dotmap.force = force
        self.torque = dotmap.torque = skew_symmetric(location) @ force
        self.cost = dotmap.cost = 1e-1 * cp.sum_squares(force)


def fixed_force_contact(force, surface, params) -> DotMap:
    constr = []
    force_skew = cp.Parameter((3, 3), value=skew_symmetric(force))
    n_vertices = len(params.simplices[0])

    if surface == 0:
        in_contact = cp.Parameter(value=0.0)
        simplices = cp.Parameter((n_vertices, 3), value=np.zeros((n_vertices, 3)))
    else:
        in_contact = cp.Parameter(value=1.0)
        simplices = cp.Parameter((n_vertices, 3), value=params.simplices[surface - 1])

    auxiliary_location = cp.Variable(3)
    location = cp.Variable(3)
    constr += [location == in_contact * auxiliary_location]

    location_weights = cp.Variable(n_vertices)  # contact location weights
    torque = - force_skew @ location

    cost = cp.sum_squares(location)
    constr += contact_surface(location, location_weights, simplices, params)

    contact = DotMap()
    contact.type = "fixed_force"
    contact.location = location
    contact.location_weights = location_weights

    contact.force_skew = force_skew
    contact.in_contact = in_contact
    contact.simplices = simplices

    contact.surface = surface
    contact.torque = torque
    contact.constr = constr
    contact.cost = cost

    return contact


def fixed_location_contact(location, surface, params) -> DotMap:
    constr = []
    location_skew = cp.Parameter((3, 3), value=skew_symmetric(location))

    if surface == 0:
        in_contact = cp.Parameter(value=0.0)
        rot = cp.Parameter((3, 3), value=np.zeros((3, 3)))
    else:
        in_contact = cp.Parameter(value=1.0)
        rot = cp.Parameter((3, 3), value=params.contact_frame_orientation[surface - 1])

    # contact force in the body frame
    auxiliary_force = cp.Variable(3)
    force = cp.Variable(3)
    constr += [force == in_contact * auxiliary_force]
    torque = location_skew @ force

    cost = cp.sum_squares(force)

    # bounded force
    constr += [force <= params.max_force]
    constr += [force >= -params.max_force]

    # friction cone
    f_local = rot.T @ force
    constr += friction_cone(f_local, params.friction_coeff)

    contact = DotMap()
    contact.type = "fixed_location"
    contact.surface = surface
    contact.rot = rot
    contact.location = location
    contact.location_skew = location_skew
    contact.in_contact = in_contact

    contact.force = force
    contact.torque = torque

    contact.constr = constr
    contact.cost = cost

    return contact


def skew_symmetric(a) -> np.ndarray:
    a1, a2, a3 = a
    A = np.array([[0, -a3, a2],
                  [a3, 0, -a1],
                  [-a2, a1, 0]])

    return A
