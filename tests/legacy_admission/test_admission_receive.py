import multiprocessing as mp
import time
import pytest
from apps.api.workers.admission import Blocked, _receive


def test_receive_maps_a_closed_peer_to_permit_channel_not_a_raw_oserror():
    left, right = mp.Pipe()
    right.close()  # on Windows the peer-closed poll() raises BrokenPipeError (WinError 109)
    try:
        with pytest.raises(Blocked, match="PERMIT_CHANNEL"):
            _receive(left, time.monotonic() + 2)
    finally:
        left.close()


def test_receive_still_reports_a_timeout_as_permit_timeout():
    left, right = mp.Pipe()
    try:
        with pytest.raises(Blocked, match="PERMIT_TIMEOUT"):
            _receive(left, time.monotonic() + 0.05)
    finally:
        left.close()
        right.close()