import pinocchio as pin
import numpy as np
from cto.kinematics import pin_ik


def full_contact(mode):
    return np.count_nonzero(mode) >= min(3, len(mode))


def no_contact(mode):
    return np.count_nonzero(mode) == 0


def contact_removed(curr_mode, next_mode):
    return np.count_nonzero(next_mode) < np.count_nonzero(curr_mode)


def contact_feasible(i, s, n, params, env):
    """IK + collision check for ONE manipulator `i` touching surface `s` at time step `n`."""
    simplices = params.simplices[s - 1]
    location = np.mean(simplices, axis=0)

    curr_pose = pin.XYZQUATToSE3(params.traj_desired.q[n])
    location_world = curr_pose.translation + curr_pose.rotation @ location

    art_i = env.articulators[i]
    # copies: pin_ik modifies q_init in place, which would silently drift config.q_home (shared class attribute)
    q, status = pin_ik(art_i.pin_robot,
                       location_world,
                       art_i.main_ee_id,
                       q_init=np.array(art_i.config.q_home, dtype=float),
                       q_null=np.array(art_i.config.q_home, dtype=float))
    if not status:
        return False
    env.set_box_pose(params.traj_desired.q[n])
    return not env.collision_detectors[i].in_collision(q, margin=-0.03)


def single_step_kinematic_feasibility(mode, n, params, env):
    """Same result as before, but each (manipulator, surface, time step) is evaluated only once:
    the answer depends on nothing else (not on the other manipulator, not on the search history),
    so it is memoised on the env. A search revisits the same few hundred combinations thousands of times."""
    cache = env.kin_feasibility_cache
    for i, s in enumerate(mode):
        if s != 0:
            key = (i, s, n)
            ok = cache.get(key)
            if ok is None:
                ok = cache[key] = contact_feasible(i, s, n, params, env)
            if not ok:
                return False
    return True


def kinematic_feasibility(mode, n, duration, params, env):
    for i in range(n, n + duration):
        if not single_step_kinematic_feasibility(mode, i, params, env):
            return False

    return True
