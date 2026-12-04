"""ork2cfd: Convert OpenRocket (.ork) designs to CFD-ready STEP, ANSYS scripts, and Workbench."""

__version__ = "0.1.0"

from .exceptions import (
    AnsysError,
    GeometryBuildError,
    GeometryValidationError,
    Ork2CfdError,
    OrkParseError,
    WorkFileError,
)
from .run_log import RunLogManager, get_run_log
from .workfile import WorkProject, load_work_file, save_work_file

__all__ = [
    "__version__",
    "Ork2CfdError",
    "OrkParseError",
    "GeometryBuildError",
    "GeometryValidationError",
    "AnsysError",
    "WorkFileError",
    "RunLogManager",
    "get_run_log",
    "WorkProject",
    "load_work_file",
    "save_work_file",
]
