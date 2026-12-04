"""Reusable constrained Bayesian fin shape optimization workflow for ork2cfd."""

from .constraints import (
    FLUTTER_FORMULA_DISPLAY,
    FlutterThicknessSensitivity,
    MachConeDiagnostics,
    compute_barrowman_cp,
    compute_fin_flutter_speed,
    compute_fin_flutter_terms,
    compute_flutter_thickness_sensitivity,
    compute_mach_cone_diagnostics,
    estimate_cg_from_ork,
    normalize_flutter_epsilon_mode,
)
from .models import (
    ACTIVE_CONTINUOUS_PARAMS,
    FLUTTER_EPSILON_MODES,
    AnalyticPreoptSummary,
    FinCandidate,
    FinDesignBounds,
    FinOptimizationConfig,
    FinOptimizationResult,
    LockedMeshCharacteristics,
    SimEvaluation,
    StabilityReport,
)
from .openrocket_bridge import detect_openrocket_installation, run_openrocket_preopt
from .parameterizer import (
    apply_candidate_to_rocket,
    candidate_from_fin,
    default_bounds_for_fin,
    resolve_target_fin,
    write_modified_ork,
)
from .plots import render_fluent_hdf5_contours, render_optimization_cd_plot
from .runner import load_locked_mesh_from_convergence, resolve_domain_mode, run_fin_optimization
from .surrogate import (
    GaussianProcessSurrogate,
    estimate_analytic_drag,
    find_analytic_optimal_candidate,
    propose_next_bo_candidate,
    sample_feasible_lhs,
)

__all__ = [
    "ACTIVE_CONTINUOUS_PARAMS",
    "FLUTTER_EPSILON_MODES",
    "FLUTTER_FORMULA_DISPLAY",
    "AnalyticPreoptSummary",
    "FinCandidate",
    "FinDesignBounds",
    "FinOptimizationConfig",
    "FinOptimizationResult",
    "FlutterThicknessSensitivity",
    "GaussianProcessSurrogate",
    "LockedMeshCharacteristics",
    "MachConeDiagnostics",
    "SimEvaluation",
    "StabilityReport",
    "apply_candidate_to_rocket",
    "candidate_from_fin",
    "compute_barrowman_cp",
    "compute_fin_flutter_speed",
    "compute_fin_flutter_terms",
    "compute_flutter_thickness_sensitivity",
    "compute_mach_cone_diagnostics",
    "default_bounds_for_fin",
    "detect_openrocket_installation",
    "estimate_analytic_drag",
    "estimate_cg_from_ork",
    "find_analytic_optimal_candidate",
    "load_locked_mesh_from_convergence",
    "normalize_flutter_epsilon_mode",
    "propose_next_bo_candidate",
    "render_fluent_hdf5_contours",
    "render_optimization_cd_plot",
    "resolve_domain_mode",
    "resolve_target_fin",
    "run_fin_optimization",
    "run_openrocket_preopt",
    "sample_feasible_lhs",
    "write_modified_ork",
]
