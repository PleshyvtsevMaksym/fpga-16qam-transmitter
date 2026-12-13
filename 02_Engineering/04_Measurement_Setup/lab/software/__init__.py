"""Software analysis: what the lab instruments cannot do (EVM, ACLR, spurs) on model or captured signals."""

import sys
from pathlib import Path

# Signals and parameters come from the transmit reference model, data recovery from the receive model
ENGINEERING = Path(__file__).resolve().parents[3]
TRANSMIT_MODEL = ENGINEERING / "01_Transmit_Reference_Model"
RECEIVE_MODEL = ENGINEERING / "05_Receive_Reference_Model"
SOFTWARE = Path(__file__).resolve().parent
for folder in (TRANSMIT_MODEL, RECEIVE_MODEL, SOFTWARE):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
