"""Deterministic CPU environment-audit toolkit for finite HMMs and POMDPs."""

from envs.hmm.audit.baselines import BaselinesReport, evaluate_baselines
from envs.hmm.audit.dynamics import DynamicsReport, analyze_dynamics
from envs.hmm.audit.geometry import (
    GeometryReport,
    LumpabilityReport,
    SteeringReport,
    SubspaceReport,
    analyze_steering,
    analyze_subspaces,
    check_lumpability,
)
from envs.hmm.audit.report import AuditReport, audit_environment
from envs.hmm.audit.spec import AuditSpec, load_spec
from envs.hmm.audit.sweep import (
    DEFAULT_OBJECTIVES,
    InvariantCheck,
    ParetoObjective,
    SweepCandidate,
    SweepResult,
    SweepRow,
    run_sweep,
)
from envs.hmm.audit.viewer import (
    build_viewer_data,
    build_viewer_data_from_sweep,
    build_viewer_environment,
    load_critiques_from_dir,
    load_trainability_artifact,
    render_viewer_html,
    safe_json_for_script,
    write_viewer_html,
)

__all__ = [
    "AuditReport",
    "AuditSpec",
    "BaselinesReport",
    "DEFAULT_OBJECTIVES",
    "DynamicsReport",
    "GeometryReport",
    "InvariantCheck",
    "LumpabilityReport",
    "ParetoObjective",
    "SteeringReport",
    "SubspaceReport",
    "SweepCandidate",
    "SweepResult",
    "SweepRow",
    "analyze_dynamics",
    "analyze_steering",
    "analyze_subspaces",
    "audit_environment",
    "build_viewer_data",
    "build_viewer_data_from_sweep",
    "build_viewer_environment",
    "check_lumpability",
    "evaluate_baselines",
    "load_critiques_from_dir",
    "load_spec",
    "load_trainability_artifact",
    "render_viewer_html",
    "run_sweep",
    "safe_json_for_script",
    "write_viewer_html",
]
