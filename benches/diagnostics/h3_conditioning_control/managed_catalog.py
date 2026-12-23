from dinkster_models.model_selections import native_loaders
from . import NODES as STANDARD, ApplyMiniMaxH3ControlLatent, MiniMaxH3Continue, MiniMaxH3Join
from .native import load_h3
native_loaders.append(load_h3)
NODES = STANDARD + (ApplyMiniMaxH3ControlLatent, MiniMaxH3Continue, MiniMaxH3Join,)
# Lane-only diagnostic: the fidelity tap observes return values; the conditioning control
# replaces the text encoder's output with a recorded tensor and fails closed (see the modules).
from . import _lane_fidelity_tap, _lane_conditioning_control
_lane_fidelity_tap.install()
_lane_conditioning_control.install()
