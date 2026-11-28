# Robotics Control Primitives

Minimal, readable starting points for writing robot controllers in Python.

This repository has two small skeleton classes. Each one handles the boilerplate for a common control-engineering workflow and leaves a clearly marked place for your own controller logic:

| File | Class | What it gives you |
|---|---|---|
| [`mujoco_skeleton.py`](mujoco_skeleton.py) | `MuJoCoControllerSkeleton` | A real-time **sense → compute → actuate → step** simulation loop in MuJoCo, with the mass matrix, bias forces and end-effector Jacobians already extracted. |
| [`cvxpy_skeleton.py`](cvxpy_skeleton.py) | `CVXPYControllerSkeleton` | A **parameterized quadratic program (QP)** compiled once with CVXPY and re-solved every control step with OSQP and warm starting. |

You can use them on their own or together. A common pattern is to compute a nominal command in the MuJoCo loop and pass it through the QP as a safety filter (torque limits, control barrier functions, contact constraints, and so on).

### 📄 Syntax cheat sheet

[`index.html`](index.html) is a searchable quick reference for the **MuJoCo Python bindings** and **CVXPY**: loading models, IDs, stepping, Jacobians, M(q), contacts, variables, parameters, atoms, constraints, solver options, DPP rules. It also has control recipes (computed torque, OSC, IK, MPC and a CBF filter). Open it in a browser or turn on GitHub Pages for the repo. Press `/` to search and click **Copy** to grab a snippet.

---

## Installation

```bash
git clone https://github.com/raj-abhishek-barad/robotics-control-primitives.git
cd robotics-control-primitives
pip install numpy cvxpy "mujoco>=3.0,<3.10"
```

CVXPY ships with the OSQP solver, so you don't need to install anything else.

> **MuJoCo version note.** `mujoco_skeleton.py` calls `mujoco.mj_fullM(self.model, self.M, self.data.qM)`, which works up to **MuJoCo 3.9**. From 3.10 onward, `MjData.qM` was removed and the function signature changed. If you use MuJoCo ≥ 3.10 (including 4.x), change that line to:
>
> ```python
> mujoco.mj_fullM(self.model, self.data, self.M)
> ```
>
> Tested with MuJoCo 3.3.7 – 3.9.0 (original line) and 3.10.0 / 4.0.1 (updated line), CVXPY 1.9.

---

## 1. MuJoCo controller skeleton

### What it does

```mermaid
flowchart LR
    A["A. Sense<br/>get_state_and_dynamics()<br/>q, dq, M, bias, ee_pos, jacp, jacr"] --> B["B. Compute<br/>compute_control(...)<br/>your controller → u (length nu)"]
    B --> C["C. Actuate & step<br/>data.ctrl = u<br/>mj_step + viewer.sync"]
    C --> D["D. Pace<br/>sleep to match<br/>model.opt.timestep"]
    D --> A
```

* **`__init__(xml_path, site_name)`** loads the model, allocates `MjData`, looks up the end-effector site ID **once** (no string lookups in the loop), and pre-allocates the mass matrix and Jacobian buffers.
* **`reset(q_init)`** resets the simulation, sets the joint positions and calls `mj_forward` so kinematics are valid before the first step.
* **`get_state_and_dynamics()`** returns:

  | Symbol | Shape | Meaning |
  |---|---|---|
  | `q` | `(nq,)` | joint positions |
  | `dq` | `(nv,)` | joint velocities |
  | `M` | `(nv, nv)` | joint-space mass matrix M(q) |
  | `bias` | `(nv,)` | C(q, q̇)q̇ + g(q) (Coriolis, centrifugal and gravity) |
  | `ee_pos` | `(3,)` | world position of the chosen site |
  | `jacp`, `jacr` | `(3, nv)` | translational and rotational site Jacobians |

* **`compute_control(...)`** is the stub you override. By default it returns `bias[:nu]`, which is pure gravity and Coriolis compensation, so the robot should simply hold still.
* **`run(duration)`** opens the passive viewer and runs the loop in real time.

### Quick start

```python
import numpy as np
from mujoco_skeleton import MuJoCoControllerSkeleton

sim = MuJoCoControllerSkeleton("path/to/model.xml", site_name="attachment_site")
sim.reset(q_init=np.zeros(7))
sim.run(duration=5.0)
```

Any MJCF model with a named `<site>` works. Robot models such as the Franka Emika Panda are available in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

### Writing your own controller

Subclass the skeleton and override `compute_control`. Here is a computed-torque (inverse-dynamics PD) joint-space controller:

```python
import numpy as np
from mujoco_skeleton import MuJoCoControllerSkeleton

class PDController(MuJoCoControllerSkeleton):
    def __init__(self, xml_path, site_name, q_des, kp=100.0, kd=20.0):
        super().__init__(xml_path, site_name)
        self.q_des, self.kp, self.kd = q_des, kp, kd

    def compute_control(self, q, dq, M, bias, ee_pos, jacp, jacr):
        n = self.nu
        ddq_des = self.kp * (self.q_des - q[:n]) - self.kd * dq[:n]
        return M[:n, :n] @ ddq_des + bias[:n]   # tau = M * ddq_des + C*dq + g
```

> The `[:nu]` slicing assumes the first `nu` degrees of freedom are driven by direct torque (`<motor>`) actuators with unit gear. If your model uses position actuators, gear ratios or extra unactuated DOFs (grippers, free bodies), map torques through your actuator layout.

---

## 2. CVXPY QP skeleton

### What it solves

$$
\begin{aligned}
u^\star = \arg\min_{u}\quad & \lVert u - u_{\text{ref}} \rVert_2^2 \\
\text{s.t.}\quad & A\,u \ge b \\
& u_{\min} \le u \le u_{\max}
\end{aligned}
$$

That is: find the control closest to a reference command that satisfies linear inequality constraints and box limits.

### Why it's structured this way

* **`cp.Parameter`** objects (`u_ref`, `A`, `b`) let you change the problem data every step **without rebuilding or recompiling** the problem. The problem follows CVXPY's DPP rules, so the canonicalization is cached after the first solve.
* **OSQP with `warm_start=True`** reuses the previous solution, which is fast when consecutive control steps are similar.
* **Infeasibility handling**: if the solver doesn't return `OPTIMAL` or `OPTIMAL_INACCURATE`, `solve()` returns zeros. There is a `TODO` to replace that with a fallback that is safe for your system (for example, a braking command or the last feasible input).

### Quick start

```bash
python cvxpy_skeleton.py
# Optimal u: [2. 5.]
```

The built-in example asks for `u_ref = [5, 5]` subject to `-u[0] ≥ -2` (that is, `u[0] ≤ 2`). The solver clips the first component and leaves the second untouched.

### Customizing

Common edits are marked with `TODO` in the file:

* **Weighted objective:** `cp.quad_form(self.u - self.u_ref, W)` with a positive-definite `W`.
* **More constraints:** add equality (`==`) or inequality rows to the `constraints` list. To keep the speed benefit, make any data that changes per step a `cp.Parameter`.
* **Extra decision variables:** for example, slack variables for soft constraints, penalized in the objective.

---

## 3. Using both together: a QP safety filter

The QP can sit between a nominal controller and the actuators. It changes the nominal command only when that command would break a constraint:

```python
import numpy as np
from cvxpy_skeleton import CVXPYControllerSkeleton

class SafePDController(PDController):
    def __init__(self, *args, tau_max=20.0, **kwargs):
        super().__init__(*args, **kwargs)
        lim = np.full(self.nu, tau_max)
        self.qp = CVXPYControllerSkeleton(n_u=self.nu, n_ineq=1, u_min=-lim, u_max=lim)

    def compute_control(self, q, dq, M, bias, ee_pos, jacp, jacr):
        tau_ref = super().compute_control(q, dq, M, bias, ee_pos, jacp, jacr)
        # Placeholder row 0·u >= -1 (always satisfied); replace with e.g. a CBF constraint
        A = np.zeros((1, self.nu))
        b = np.array([-1.0])
        return self.qp.solve(tau_ref, A, b)
```

To turn this into a **control barrier function (CBF)** filter, write the barrier condition ḣ(x, u) + α·h(x) ≥ 0 so that it is linear in `u` (row `A`, scalar `b`). Then fill in `A` and `b` from the state, `M`, `bias` and the Jacobians at each step.

---

## Design principles

* **No allocations or string lookups in the hot loop.** IDs and buffers are created in `__init__`.
* **Compile once, solve many times.** The QP structure is fixed, and only the parameter values change.
* **One clear extension point per file.** Override `compute_control`, or edit the objective and constraints.
* **Copies at the boundary.** State and dynamics are returned as copies, so controller code can't accidentally change the simulator's internal buffers.

## Roadmap ideas

- [ ] Operational-space control (OSC) example using `jacp` / `jacr`
- [ ] CBF safety filter example (joint limits, workspace obstacles)
- [ ] Linear MPC skeleton (multi-step horizon QP)
- [ ] `requirements.txt` and a sample MJCF model

## Contributing

Issues and pull requests are welcome, especially new primitives that follow the same pattern: small, self-contained and easy to extend.

## License

No license has been chosen yet. Until one is added, default copyright applies. Consider adding an `MIT` or `BSD-3-Clause` `LICENSE` file if you want others to reuse the code.
