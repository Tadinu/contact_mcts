import pinocchio as pin
import numpy as np

from cto.kinematics import pin_jac


class ImpedanceController:
    def __init__(self, P, D, pin_robot, frame_id):
        # setup control parameters
        self.P = np.asarray(P, dtype=float)
        self.D = np.asarray(D, dtype=float)
        self.pin_robot = pin_robot
        self.frame_id = frame_id

    def compute_torque(self, q, dq, x_ref, dx_ref, f_ref):
        J = pin_jac(self.pin_robot, self.frame_id, q)
        Jov = J[:3]
        x = self.pin_robot.data.oMf[self.frame_id].translation
        dx = Jov @ dq
        force_des = self.P @ (x_ref - x) + self.D @ (dx_ref - dx) + f_ref
        return Jov.T @ force_des


class NullspaceImpedanceController(ImpedanceController):
    """Cartesian impedance + feed-forward force at the tool tip, plus a null-space posture task.

    Same call signature as cto.controllers.ImpedanceController, so it is a drop-in replacement:
        tau = J^T [ P (x_ref - x) + D (dx_ref - dx) + f_ref ]  +  N^T [ Kn (q_null - q) - Dn dq ]
    with N^T = I - J^T (J^+)^T projecting the posture torque into the null space of the 3D tip task.
    Gravity compensation is done by the environment (qfrc_bias), not here.
    """

    def __init__(self, P, D, pin_robot, frame_id, q_null, Kn=5.0, Dn=1.0):
        super().__init__(P, D, pin_robot, frame_id)
        self.q_null = np.asarray(q_null, dtype=float)
        self.Kn, self.Dn = Kn, Dn

    def compute_torque(self, q, dq, x_ref, dx_ref, f_ref):
        # Jov: 3 x nv, world-aligned
        J = pin_jac(self.pin_robot, self.frame_id, q)
        J = J[:3]

        x = self.pin_robot.data.oMf[self.frame_id].translation
        dx = J @ dq
        force_des = self.P @ (x_ref - x) + self.D @ (dx_ref - dx) + f_ref
        tau = J.T @ force_des

        N_T = np.eye(len(q)) - J.T @ np.linalg.pinv(J.T)  # null-space projector (transposed)
        tau += N_T @ (self.Kn * (self.q_null - q) - self.Dn * dq)
        return tau


class OperationalSpaceController(NullspaceImpedanceController):
    """Dynamically consistent Operational Space Controller (3D position + null-space posture).

    tau = J^T [ Lambda (ddx_ref + P (x_ref - x) + D (dx_ref - dx) - dJ dq) + f_ref ]
              + N^T [ Kn (q_null - q) - Dn dq ]

    Note: Assumes external bias compensation (e.g., MuJoCo's data.qfrc_bias) is already
    added by the simulator, so gravity + Coriolis joint torques (h(q, dq)) are omitted here.
    """

    def __init__(self, P, D, pin_robot, frame_id, q_null, Kn=5.0, Dn=1.0,
                 damping=1e-4, use_dJ=True):
        super().__init__(P, D, pin_robot, frame_id, q_null, Kn, Dn)
        self.damping = damping  # Damping factor for singularity robustness
        self.use_dJ = use_dJ

    def compute_torque(self, q, dq, x_ref, dx_ref, f_ref, ddx_ref=None):
        pin_model = self.pin_robot.model
        pin_data = self.pin_robot.data
        if ddx_ref is None:
            ddx_ref = np.zeros(3)

        # 1- Calc Kinematics, Jacobians, and Mass Matrix M(q)
        pin.computeAllTerms(pin_model, pin_data, q, dq)
        pin.updateFramePlacements(pin_model, pin_data)

        # M is only upper-triangular after crba/computeAllTerms; symmetrize it
        M = pin_data.M.copy()
        M = np.triu(M) + np.triu(M, 1).T
        M_inv = np.linalg.inv(M)

        # World-aligned 3D linear Jacobian
        J_full = pin.getFrameJacobian(
            pin_model, pin_data, self.frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        J = J_full[:3]

        # 2- Task-space state and acceleration command
        x = pin_data.oMf[self.frame_id].translation
        dx = J @ dq
        ddx_cmd = ddx_ref + self.P @ (x_ref - x) + self.D @ (dx_ref - dx)

        # Optional: subtract J_dot * dq drift term (helpful at high velocities)
        if self.use_dJ:
            pin.computeJointJacobiansTimeVariation(pin_model, pin_data, q, dq)
            dJ_full = pin.getFrameJacobianTimeVariation(
                pin_model, pin_data, self.frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            ddx_cmd -= dJ_full[:3] @ dq

        # 3- Task-space inertia Lambda = (J M^-1 J^T + damping*I)^-1
        J_Minv_JT = J @ M_inv @ J.T
        Lambda = np.linalg.inv(J_Minv_JT + (self.damping ** 2) * np.eye(3))

        # Task-space force + feed-forward contact force
        task_force = Lambda @ ddx_cmd + f_ref
        tau_task = J.T @ task_force

        # 4- Dynamically consistent null-space projector: N^T = I - J^T J_bar^T
        # where J_bar = M^-1 J^T Lambda
        J_bar = M_inv @ J.T @ Lambda
        N_T = np.eye(pin_model.nv) - J.T @ J_bar.T

        ddq = self.Kn * (self.q_null - q) - self.Dn * dq
        tau_null = N_T @ ddq

        return tau_task + tau_null
