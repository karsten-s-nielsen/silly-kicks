"""Version gates for the declared pandas floor (``pandas>=2.1.1``, ``numpy>=1.26.0``; ADR-057).

pandas 2.2.1 compares a read-only object-dtype array with a scalar. Before it, the compare needs a writeable buffer
and raises "buffer source array is read-only". :data:`PANDAS_COMPARES_READ_ONLY_OBJECT` is the gate;
:mod:`silly_kicks.id_compat` copies such an input on the earlier versions only. (The nullable id reads use
``id_compat._raw_ids``, ADR-019.)
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

__all__ = ["PANDAS_COMPARES_READ_ONLY_OBJECT"]

_PANDAS = np.lib.NumpyVersion(pd.__version__)

#: pandas compares a read-only object-dtype array with a scalar (pandas >= 2.2.1, measured at the floor job).
PANDAS_COMPARES_READ_ONLY_OBJECT: Final[bool] = _PANDAS >= "2.2.1"
