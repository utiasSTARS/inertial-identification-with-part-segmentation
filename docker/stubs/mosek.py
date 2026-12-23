"""Free stand-in for the MOSEK Python module (commercial licence).

The estimators call cvxpy with solver=MOSEK. Importing this module redirects
these calls to Clarabel, an open-source interior-point conic solver shipped
with cvxpy. The optimisation problems themselves are unchanged and convex.
"""
import cvxpy as cp

if not hasattr(cp, "Problem"):
    # cvxpy itself is probing for MOSEK while it is being imported: answer "not installed".
    raise ImportError("MOSEK is not installed; this is a stand-in module")


class iparam:
    intpnt_solve_form = "intpnt_solve_form"


class solveform:
    dual = "dual"


# Settings tried in turn: (tolerance, static regularisation). The defaults of
# Clarabel are 1e-8 for both. The default regularisation is larger than some
# entries of the pseudo-inertia matrix of the lightest object (ruler, 9 g), for
# which the default setting fails.
SETTINGS = ((1e-12, 1e-8), (1e-10, 1e-8), (1e-10, 1e-12), (1e-8, 1e-8), (1e-8, 1e-12))
SOLVES = {}
_original_solve = cp.Problem.solve


def _solve_without_mosek(self, *args, **kwargs):
    if kwargs.get("solver") != cp.MOSEK:
        return _original_solve(self, *args, **kwargs)
    kwargs.pop("mosek_params", None)
    kwargs["solver"] = cp.CLARABEL
    for tolerance, regularization in SETTINGS:
        kwargs.update(tol_gap_abs=tolerance, tol_gap_rel=tolerance, tol_feas=tolerance,
                      static_regularization_constant=regularization)
        try:
            result = _original_solve(self, *args, **kwargs)
        except cp.SolverError:
            continue
        if self.status == cp.OPTIMAL:
            key = (tolerance, regularization)
            SOLVES[key] = SOLVES.get(key, 0) + 1
            return result
    raise cp.SolverError("Clarabel found no optimal solution with any setting")


cp.Problem.solve = _solve_without_mosek
