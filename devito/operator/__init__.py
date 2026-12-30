# Initialize Pass first. The IR subclasses it in cluster_pass, and the
# concrete passes in turn import the IR.
import devito.passes  # noqa

from .operator import Operator  # noqa
from .profiling import NcuProfiling, profiler_registry  # noqa
from .registry import operator_registry  # noqa
