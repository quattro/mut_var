"""Array-based mixture fitting, curve evaluation and simulation kernels."""

from .curve_fit import (
    CurveFitResult,
    CurveMethod,
    evaluate_curve_fit,
    fit_curve_model,
)
from .joint_curve import evaluate_joint_curve_fit, fit_joint_curve_model, JointCurveFitResult, JointCurveMethod
from .mixture_fit import (
    fit_baseline,
    fit_refit_step,
    FitState,
    Params,
    prepare_fit_state,
)
from .simulate import simulate_mixture_data, SimulationArrays

__all__ = [
    "JointCurveFitResult",
    "JointCurveMethod",
    "fit_joint_curve_model",
    "evaluate_joint_curve_fit",
    "FitState",
    "Params",
    "CurveFitResult",
    "CurveMethod",
    "evaluate_curve_fit",
    "fit_baseline",
    "fit_curve_model",
    "fit_refit_step",
    "prepare_fit_state",
    "simulate_mixture_data",
    "SimulationArrays",
]
