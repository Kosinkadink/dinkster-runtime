from dinkster_models.model_selections import native_loaders
from . import NODES as STANDARD, ApplyMiniMaxH3ControlLatent, MiniMaxH3Continue, MiniMaxH3Join
from .native import load_h3
native_loaders.append(load_h3)
NODES = STANDARD + (ApplyMiniMaxH3ControlLatent, MiniMaxH3Continue, MiniMaxH3Join,)
# Lane-only fidelity capture: observes return values, changes none (see the module).
from . import _lane_fidelity_tap
_lane_fidelity_tap.install()
