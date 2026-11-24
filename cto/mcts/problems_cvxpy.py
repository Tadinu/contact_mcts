import os

os.environ["GRB_LICENSE_FILE"] = os.path.expanduser("~/GUROBI/gurobi.lic")
import cvxpy as cp

print("CVXPY - Installed solvers:", cp.installed_solvers())

from dotmap import DotMap
import numpy as np

from cto.mcts.contacts_cvxpy import skew_symmetric, fixed_force_contact, fixed_location_contact
from cto.mcts.problems_utils import (initialize_locations, initialize_forces, transform_locations_world,
                                     transform_forces_world)

CVXPY_DEFAULT_SOVER = "GUROBI"


class ForceProblemCvxpy(object):
    def __init__(self, locations, contact_plan, params):
        self.horizon = len(contact_plan)
        self.contact_plan = contact_plan
        self.params = params
        self.locations = locations

    def setup(self):
        self.contacts = []
        self.constr = []
        self.costs = []

        traj_desired = self.params.traj_desired
        for i in range(self.horizon):
            # i: index along the given contact_plan
            # n: time index along the whole trajectory
            cur_mode, n = self.contact_plan[i]
            cur_contacts = []

            for c, s in enumerate(cur_mode):
                flc = fixed_location_contact(self.locations[i][c], s, self.params)
                cur_contacts.append(flc)
                self.costs.append(flc.cost)
                self.constr += flc.constr

            # environment contacts
            for ec in self.params.environment_contacts[n]:
                cur_contacts.append(ec)
                self.costs.append(ec.cost)
                self.constr += ec.constr

            self.contacts.append(cur_contacts)

            # newton equation
            total_force = cp.sum([c.force for c in cur_contacts])
            self.costs.append(1e4 * cp.sum_squares(total_force - traj_desired.total_force[n]))
            # euler equation
            total_torque = cp.sum([c.torque for c in cur_contacts])
            self.costs.append(1e6 * cp.sum_squares(total_torque - traj_desired.total_torque[n]))

        self.objective = cp.Minimize(cp.sum(self.costs))
        self.prob = cp.Problem(self.objective, self.constr)

    def update(self, contact_plan, locations):
        self.contact_plan = contact_plan
        self.locations = locations

        for i in range(self.horizon):
            # i: index along the given contact_plan
            # n: time index along the whole trajectory
            cur_mode, n = self.contact_plan[i]

            for c, s in enumerate(cur_mode):
                flc = self.contacts[i][c]
                flc.location = self.locations[i][c]
                flc.location_skew.value = skew_symmetric(flc.location)
                flc.surface = s

                if s == 0:
                    flc.in_contact.value = 0.0
                    flc.orn.value = np.zeros((3, 3))
                else:
                    flc.in_contact.value = 1.0
                    flc.orn.value = self.params.contact_frame_orientation[s - 1]

    def solve(self, verbose=False):
        sol = self.prob.solve(solver=cp.GUROBI, warm_start=False, verbose=verbose)

        return sol, self.prob

    def get_forces(self):
        forces = []
        for i in range(self.horizon):
            force = []
            for c in self.contacts[i]:
                force.append(c.force.value)
            forces.append(force)
        return forces


class LocationProblemCvxpy(object):
    def __init__(self, forces, contact_plan, params):
        self.horizon = len(contact_plan)
        self.contact_plan = contact_plan
        self.params = params
        self.forces = forces
        self.sticking = cp.Parameter((self.horizon, self.params.n_contacts),
                                     value=np.zeros((self.horizon, self.params.n_contacts)))
        self.environment_torque = cp.Parameter((self.horizon, 3),
                                               value=np.zeros((self.horizon, 3)))

    def set_sticking_contact_flags(self):
        # setup sticking contact parameters
        for i in range(self.horizon):
            # i: index along the given contact plan
            # n: time index along the whole trajectory
            cur_mode, _ = self.contact_plan[i]
            if i >= 1:
                prev_mode, _ = self.contact_plan[i - 1]
                for c, s in enumerate(cur_mode):
                    if s == prev_mode[c] and s != 0:
                        self.sticking.value[i, c] = 1
                    else:
                        self.sticking.value[i, c] = 0

    def set_environment_torque(self):
        """
        - Torque of the (fixed-location) environment contacts about the body origin, from the forces of the force problem:
        tau_env = sum_c  r_c x f_c.
        - self.forces[i] lists the manipulator forces first, then the environment-contact forces in the order of
        params.environment_contacts[n].
        -> NOTE: Computed from the force list rather than from `ec.torque.value`: those cvxpy values are None until the
        force problem has been solved!
        """
        tau = np.zeros((self.horizon, 3))
        for i in range(self.horizon):
            cur_mode, n = self.contact_plan[i]
            env_forces = self.forces[i][len(cur_mode):]
            for ec, f in zip(self.params.environment_contacts[n], env_forces):
                tau[i] += np.cross(ec.location, f)
        self.environment_torque.value = tau

    def setup(self):
        self.contacts = []
        self.constr = []
        self.costs = []

        for i in range(self.horizon):
            # i: index along the given contact plan
            # n: time index along the whole trajectory
            cur_mode, n = self.contact_plan[i]
            cur_contacts = []

            for c, s in enumerate(cur_mode):
                ffc = fixed_force_contact(self.forces[i][c], s, self.params)
                cur_contacts.append(ffc)
                self.costs.append(ffc.cost)
                self.constr += ffc.constr

                # sticking contact constraints
                if i >= 1:
                    prev_ffc = self.contacts[i - 1][c]
                    self.constr.append(self.sticking[i, c] * (ffc.location_weights - prev_ffc.location_weights) == 0)

            # environment contact locations are fixed, no need to add into contact list
            self.contacts.append(cur_contacts)

            # euler equation
            total_torque = cp.sum([ffc.torque for ffc in cur_contacts]) + self.environment_torque[i]
            self.costs.append(1e6 * cp.sum_squares(total_torque - self.params.traj_desired.total_torque[n]))

        self.objective = cp.Minimize(cp.sum(self.costs))
        self.prob = cp.Problem(self.objective, self.constr)

    def update(self, contact_plan, forces):
        self.contact_plan = contact_plan
        self.forces = forces

        self.set_sticking_contact_flags()
        self.set_environment_torque()
        n_vertices = len(self.params.simplices[0])

        for i in range(self.horizon):
            # i: index along the given contact_plan
            # n: time index along the whole trajectory
            cur_mode, n = self.contact_plan[i]

            for c, s in enumerate(cur_mode):
                ffc = self.contacts[i][c]
                ffc.force = self.forces[i][c]
                ffc.force_skew.value = skew_symmetric(ffc.force)
                ffc.surface = s

                if s == 0:
                    ffc.in_contact.value = 0.0
                    ffc.simplices.value = np.zeros((n_vertices, 3))
                else:
                    ffc.in_contact.value = 1.0
                    ffc.simplices.value = self.params.simplices[s - 1]

    def solve(self, verbose=False):
        sol = self.prob.solve(solver=CVXPY_DEFAULT_SOVER, warm_start=False, verbose=verbose)
        return sol, self.prob

    def get_locations(self):
        locations = []

        for i in range(self.horizon):
            location = []
            for c in self.contacts[i]:
                if isinstance(c.location, np.ndarray):
                    location.append(c.location)
                else:
                    location.append(c.location.value)
            location += [ec.location for ec in self.params.environment_contacts[i]]
            locations.append(location)
        return locations


class BiconvexProblemCvxpy(object):
    def __init__(self, contact_plan, params, max_it=2):
        self.contact_plan = contact_plan
        self.params = params
        self.locations = initialize_locations(contact_plan, self.params)
        self.forces = initialize_forces(contact_plan, self.params)
        self.max_it = max_it

        self.fp = ForceProblemCvxpy(self.locations, contact_plan, self.params)
        self.lp = LocationProblemCvxpy(self.forces, contact_plan, self.params)

    def setup(self):
        self.fp.setup()
        self.lp.setup()

    def update(self, contact_plan):
        self.contact_plan = contact_plan
        self.locations = initialize_locations(contact_plan, self.params)
        self.forces = initialize_forces(contact_plan, self.params)
        self.fp.update(contact_plan, self.locations)
        self.lp.update(contact_plan, self.forces)

    def solve(self, verbose=False):
        cost = 0
        for _ in range(self.max_it):
            # Alternativing solves [location] <-> [force]
            # Solve force -> fed to [location problem]
            fp_cost, _ = self.fp.solve(verbose=verbose)
            self.forces = self.fp.get_forces()
            self.lp.update(self.contact_plan, self.forces)

            # Solve location -> fed to [force problem]
            lp_cost, _ = self.lp.solve(verbose=verbose)
            self.locations = self.lp.get_locations()
            # feed the optimised locations back into the force problem, without which a 2nd pass changes nothing!
            self.fp.update(self.contact_plan, self.locations)
            cost += fp_cost + lp_cost

        sol = DotMap()
        sol.cost = cost
        sol.force_residual, sol.torque_residual = self.wrench_residuals()
        sol.forces = self.forces
        sol.locations = self.locations
        sol.forces_world = transform_forces_world(self.forces, self.params)
        sol.locations_world = transform_locations_world(self.locations, self.params)
        sol.contacts = self.lp.contacts
        return sol

    def wrench_residuals(self):
        """Per-step ||sum f - f_des|| and ||sum r x f - tau_des|| for the current solution."""
        traj_desired = self.params.traj_desired
        rf, rt = [], []
        for i in range(len(self.contact_plan)):
            n = self.contact_plan[i][1]
            f = np.sum(self.forces[i], axis=0)
            t = np.sum(np.cross(self.locations[i], self.forces[i]), axis=0)
            rf.append(np.linalg.norm(f - traj_desired.total_force[n]))
            rt.append(np.linalg.norm(t - traj_desired.total_torque[n]))
        return np.array(rf), np.array(rt)
