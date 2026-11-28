import numpy as np
import cvxpy as cp


class CVXPYControllerSkeleton:
    def __init__(self, n_u: int, n_ineq: int, u_min: np.ndarray, u_max: np.ndarray):
        # 1. Decision variable (what the solver chooses)
        self.u = cp.Variable(n_u)

        # 2. Parameters (values updated at every control step without recompiling)
        self.u_ref = cp.Parameter(n_u)
        self.A = cp.Parameter((n_ineq, n_u))
        self.b = cp.Parameter(n_ineq)

        # 3. Objective function (scalar convex expression)
        # TODO: Adjust objective (e.g., cp.quad_form(self.u - self.u_ref, W))
        objective = cp.Minimize(cp.sum_squares(self.u - self.u_ref))

        # 4. Constraints list
        # TODO: Add/modify inequality (<=, >=) or equality (==) constraints
        constraints = [
            self.A @ self.u >= self.b,
            self.u >= u_min,
            self.u <= u_max,
        ]

        # 5. Compile problem once
        self.prob = cp.Problem(objective, constraints)

    def solve(self, u_ref_val: np.ndarray, A_val: np.ndarray, b_val: np.ndarray) -> np.ndarray:
        """Assigns parameter values, solves the QP, and returns optimal control."""
        self.u_ref.value = u_ref_val
        self.A.value = A_val
        self.b.value = b_val

        self.prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)

        if self.prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            # TODO: Insert safe fallback action if constraints become infeasible
            return np.zeros(self.u.shape)

        return self.u.value.copy()


if __name__ == "__main__":
    # Example usage:
    qp = CVXPYControllerSkeleton(
        n_u=2,
        n_ineq=1,
        u_min=np.array([-10.0, -10.0]),
        u_max=np.array([10.0, 10.0]),
    )
    u_opt = qp.solve(
        u_ref_val=np.array([5.0, 5.0]),
        A_val=np.array([[-1.0, 0.0]]),
        b_val=np.array([-2.0]),  # Enforces -u[0] >= -2.0  =>  u[0] <= 2.0
    )
    print("Optimal u:", u_opt)
