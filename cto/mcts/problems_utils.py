import numpy as np
import pinocchio as pin
from cto.trajectory import integrate_trajectory


def initialize_locations(contact_plan, params):
    horizon = params.horizon
    locations = []
    for i in range(horizon):
        location = []
        mode = contact_plan[i][0]
        for s in mode:
            if s == 0:
                location.append(np.zeros(3))
            else:
                location.append(np.mean(params.simplices[s - 1], axis=0))
        location += [ec.location for ec in params.environment_contacts[i]]
        locations.append(location)
    return locations


def initialize_forces(contact_plan, params):
    horizon = params.horizon
    forces = []
    for i in range(horizon):
        force = [np.zeros(3) for _ in contact_plan[i][0]]
        force += [np.zeros(3) for _ in params.environment_contacts[i]]
        forces.append(force)
    return forces


def transform_locations_world(locations_body, params):
    q = params.traj_desired.q
    locations_world = []
    for n in range(params.horizon):
        curr_pose = pin.XYZQUATToSE3(q[n])
        p, R = curr_pose.translation, curr_pose.rotation
        locations_world.append([p + R @ r for r in locations_body[n]])
    return locations_world


def transform_forces_world(forces_body, params):
    q = params.traj_desired.q
    forces_world = []
    for n in range(params.horizon):
        R = pin.XYZQUATToSE3(q[n]).rotation
        forces_world.append([R @ f for f in forces_body[n]])
    return forces_world


def integrate_solution(sol, params, idx_start=None, idx_end=None):
    if idx_start is None:
        idx_start = 0
    if idx_end is None:
        idx_end = len(params.traj_desired.q)

    traj_length = idx_end - idx_start
    total_force = np.zeros((traj_length, 3))
    total_torque = np.zeros((traj_length, 3))

    pose_start = params.traj_desired.q[idx_start]
    forces = sol.forces[idx_start:idx_end]
    locations = sol.locations[idx_start:idx_end]

    for n in range(traj_length):
        total_force[n] = np.sum(forces[n], axis=0)
        total_torque[n] = np.sum(np.cross(locations[n], forces[n]), axis=0)

    return integrate_trajectory(pose_start, idx_start, idx_end,
                                total_force, total_torque, params)
