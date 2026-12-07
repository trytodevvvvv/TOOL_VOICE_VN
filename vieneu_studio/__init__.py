import warnings
from importlib.metadata import PackageNotFoundError, version

warnings.filterwarnings("ignore", module="torchaudio")
warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message="invalid escape sequence",
    module="pydub.utils",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    module="torch.distributed.algorithms.ddp_comm_hooks",
)

try:
    __version__ = version("vieneu-studio")
except PackageNotFoundError:
    __version__ = "3.1.0"

__all__ = [
    "VieNeuGenerationConfig",
    "OmniVoiceGenerationConfig",
    "VoiceClonePrompt",
]


def __getattr__(name):
    if name in ("VieNeuGenerationConfig", "OmniVoiceGenerationConfig", "VoiceClonePrompt"):
        from vieneu_studio.models import config as _cfg
        val = getattr(_cfg, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
