"""MareNostrum 5 orchestration for Vector Inference."""

from vec_inf.mn5.config import MN5Config, load_config
from vec_inf.mn5.service import MN5Service


__all__ = ["MN5Config", "MN5Service", "load_config"]
