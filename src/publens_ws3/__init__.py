"""PubLens WS3: cited AI overview + citation check + LLM-judge verification."""
from .config import Config, load_config
from .overview import OverviewPipeline, get_pipeline, overview, render_text
from .schemas import Hit, OverviewResult

__all__ = ["overview", "OverviewPipeline", "get_pipeline", "render_text", "Config",
           "load_config", "Hit", "OverviewResult"]
__version__ = "0.1.0"
