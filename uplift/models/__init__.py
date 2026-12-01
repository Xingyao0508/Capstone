"""Model registry: name -> factory(num, cat). Add a model here and every script picks it up."""
from .base import UpliftModel
from .segment import SegmentUplift, ConstantATE
from .meta import SLearner, TLearner, XLearner, DRLearnerModel, CausalForestModel
from .team import TeamTLearnerXGB, TeamTwoPartXGB

FS_ONLY = (3,)

REGISTRY = {
    "Segment_FS_only (recommended)": lambda num, cat: SegmentUplift(allowed_actions=FS_ONLY,
                                                                    name="Segment_FS_only (recommended)"),
    "Segment_all_actions": lambda num, cat: SegmentUplift(name="Segment_all_actions"),
    "Constant_ATE": lambda num, cat: ConstantATE(),
    "S_learner": SLearner,
    "T_learner": TLearner,
    "X_learner": XLearner,
    "DR_learner": DRLearnerModel,
    "Causal_forest": CausalForestModel,
    "Team_T_learner_XGB": TeamTLearnerXGB,
    "Team_two_part_XGB": TeamTwoPartXGB,
}


def build(name, num, cat):
    return REGISTRY[name](num, cat)
