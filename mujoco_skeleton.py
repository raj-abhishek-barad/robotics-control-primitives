import time
import numpy as np
import mujoco
import mujoco.viewer


class MuJoCoControllerSkeleton:
    def __init__(self, xml_path: str, site_name: str):
        # 1. Load model and allocate state data
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # 2. Lookup IDs once (never do string lookups inside the control loop)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        self.nv = self.model.nv
        self.nu = self.model.nu

        # 3. Pre-allocate arrays for dynamics/kinematics
        self.M = np.zeros((self.nv, self.nv))
        self.jacp = np.zeros((3, self.nv))
        self.jacr = np.zeros((3, self.nv))

    def reset(self, q_init: np.ndarray):
        """Sets initial state and updates kinematics without advancing time."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[: len(q_init)] = q_init
        mujoco.mj_forward(self.model, self.data)

    def get_state_and_dynamics(self):
        """Extracts standard rigid-body terms at the current timestep."""
        q = self.data.qpos.copy()
        dq = self.data.qvel.copy()

        # Mass matrix M(q) and bias vector C(q, dq)*dq + g(q)
        mujoco.mj_fullM(self.model, self.M, self.data.qM)
        bias = self.data.qfrc_bias.copy()

        # End-effector position and translational/rotational Jacobians
        ee_pos = self.data.site_xpos[self.site_id].copy()
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site_id)

        return q, dq, self.M.copy(), bias, ee_pos, self.jacp.copy(), self.jacr.copy()

    def compute_control(self, q, dq, M, bias, ee_pos, jacp, jacr) -> np.ndarray:
        """
        TODO: Replace this stub with your controller (PD, OSC, MPC, or CBF filter).
        Must return a 1D numpy array of length `self.nu`.
        """
        tau = bias[: self.nu]  # Default stub: pure gravity/Coriolis compensation
        return tau

    def run(self, duration: float = 5.0):
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running() and self.data.time < duration:
                t0 = time.time()

                # Step A: Sense state & dynamics
                state = self.get_state_and_dynamics()

                # Step B: Compute control command
                u = self.compute_control(*state)

                # Step C: Actuate and step physics
                self.data.ctrl[:] = u
                mujoco.mj_step(self.model, self.data)
                viewer.sync()

                # Step D: Keep real-time pacing
                dt = self.model.opt.timestep - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)


if __name__ == "__main__":
    # Example usage:
    # sim = MuJoCoControllerSkeleton("path/to/model.xml", site_name="attachment_site")
    # sim.reset(q_init=np.zeros(7))
    # sim.run(duration=5.0)
    pass
