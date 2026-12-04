"""ReDy: Representation Dynamics-Guided Conditional Computation for Efficient Event-based Object Detection."""

from redy.allocator import (
    AllocationDecision,
    AllocationStats,
    CausalBaselineAllocator,
    ReDyAllocator,
    compute_dynamics_residual,
    compute_event_count_change,
    compute_input_variation,
    compute_repr_difference,
    extract_representation,
    predict_representation,
)
from redy.models import (
    LightweightBlock,
    LightweightEvRTDETRPath,
    ReDyEvRTDETRDetector,
    ReDyRVTDetector,
    ReDySASTDetector,
    ReDySMambaDetector,
    build_lightweight_blocks,
)

__all__ = [
    "AllocationDecision",
    "AllocationStats",
    "CausalBaselineAllocator",
    "LightweightBlock",
    "LightweightEvRTDETRPath",
    "ReDyAllocator",
    "ReDyEvRTDETRDetector",
    "ReDyRVTDetector",
    "ReDySASTDetector",
    "ReDySMambaDetector",
    "build_lightweight_blocks",
    "compute_dynamics_residual",
    "compute_event_count_change",
    "compute_input_variation",
    "compute_repr_difference",
    "extract_representation",
    "predict_representation",
]
