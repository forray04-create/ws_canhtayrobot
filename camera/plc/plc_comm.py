"""
Communication between the laptop and a Siemens S7-1214C DC/DC/DC PLC over Ethernet (S7 protocol, python-snap7).

=========================  REQUIRED TIA PORTAL SETUP  =========================
1. PLC > Properties > PROFINET interface > Ethernet addresses: set the IP (e.g. 192.168.0.1).
   The laptop must be on the same subnet (e.g. 192.168.0.10 / 255.255.255.0).
2. PLC > Properties > Protection & Security > Connection mechanisms:
   tick "Permit access with PUT/GET communication from remote partner".
3. Create a data block DB1 named "PC_Data". Right-click > Properties > Attributes:
   UNTICK "Optimized block access" (so the offsets below are fixed).
4. Declare DB1 exactly in this order (offsets will match the Offset column in TIA):

   Name          Type    Offset   Direction    Meaning
   ----------------------------------------------------------------------
   Cmd_Start     Bool    0.0      PC -> PLC    START pulse
   Cmd_Stop      Bool    0.1      PC -> PLC    STOP pulse
   Cmd_EStop     Bool    0.2      PC -> PLC    software E-STOP pulse
   Cmd_Reset     Bool    0.3      PC -> PLC    reset E-STOP pulse
   Cmd_Move      Bool    0.4      PC -> PLC    "new target coordinates" pulse
   Target_X      Real    2.0      PC -> PLC    target X (mm)
   Target_Y      Real    6.0      PC -> PLC    target Y (mm)
   Target_Z      Real    10.0     PC -> PLC    target Z (mm)
   Sts_Running   Bool    14.0     PLC -> PC    robot running
   Sts_EStop     Bool    14.1     PLC -> PC    E-STOP active
   Sts_Busy      Bool    14.2     PLC -> PC    moving
   Sts_Error     Bool    14.3     PLC -> PC    error
   Actual_X      Real    16.0     PLC -> PC    current X (mm)
   Actual_Y      Real    20.0     PLC -> PC    current Y (mm)
   Actual_Z      Real    24.0     PLC -> PC    current Z (mm)
   Heartbeat     Int     28.0     PLC -> PC    counter the PLC increments (connection check)

5. Download to the PLC. The S7-1200 uses rack = 0, slot = 1.

SAFETY: the software E-STOP button is only an auxiliary signal. The robot MUST have a hardwired
E-STOP button connected to the PLC inputs / power circuit; never rely on the laptop for it.
================================================================================
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import snap7
from snap7 import util

# ---------- connection settings (change to match your PLC) ----------
PLC_IP = "192.168.0.1"
RACK = 0
SLOT = 1
DB_NUMBER = 1

# ---------- DB1 layout (must match the table above) ----------
CMD_BYTE = 0
BIT_START, BIT_STOP, BIT_ESTOP, BIT_RESET, BIT_MOVE = 0, 1, 2, 3, 4
TARGET_X, TARGET_Y, TARGET_Z = 2, 6, 10
STS_BYTE = 14
BIT_RUNNING, BIT_ESTOP_ACTIVE, BIT_BUSY, BIT_ERROR = 0, 1, 2, 3
ACTUAL_X, ACTUAL_Y, ACTUAL_Z = 16, 20, 24
HEARTBEAT = 28
DB_SIZE = 30

PULSE_TIME = 0.1  # seconds a command bit is held True; the PLC should react on its rising edge


@dataclass
class PLCStatus:
    running: bool
    estop: bool
    busy: bool
    error: bool
    x: float
    y: float
    z: float
    heartbeat: int


class PLCClient:
    """Thread-safe wrapper around snap7.Client for the DB1 layout above."""

    def __init__(self, ip: str = PLC_IP, rack: int = RACK, slot: int = SLOT, db: int = DB_NUMBER):
        self.ip, self.rack, self.slot, self.db = ip, rack, slot, db
        self._client = snap7.client.Client()
        self._lock = threading.Lock()

    # ---------- connection ----------
    def connect(self) -> bool:
        with self._lock:
            try:
                self._client.connect(self.ip, self.rack, self.slot)
            except Exception as exc:  # snap7 raises RuntimeError / socket errors
                print(f"[PLC] Could not connect to {self.ip}: {exc}")
                return False
            return self._client.get_connected()

    def disconnect(self):
        with self._lock:
            if self._client.get_connected():
                self._client.disconnect()

    @property
    def connected(self) -> bool:
        try:
            return self._client.get_connected()
        except Exception:
            return False

    def cpu_state(self) -> str:
        with self._lock:
            return self._client.get_cpu_state()  # e.g. "S7CpuStatusRun"

    # ---------- low level ----------
    def _write_bit(self, byte: int, bit: int, value: bool):
        # Byte 0 is written only by the PC, so read-modify-write is safe here.
        data = self._client.db_read(self.db, byte, 1)
        util.set_bool(data, 0, bit, value)
        self._client.db_write(self.db, byte, data)

    def _pulse(self, bit: int):
        with self._lock:
            self._write_bit(CMD_BYTE, bit, True)
            time.sleep(PULSE_TIME)
            self._write_bit(CMD_BYTE, bit, False)

    # ---------- commands ----------
    def start(self):
        self._pulse(BIT_START)

    def stop(self):
        self._pulse(BIT_STOP)

    def estop(self):
        self._pulse(BIT_ESTOP)

    def reset(self):
        self._pulse(BIT_RESET)

    def send_target(self, x: float, y: float, z: float):
        """Write the X/Y/Z target, then pulse Cmd_Move so the PLC knows new coordinates arrived."""
        data = bytearray(12)
        util.set_real(data, 0, x)
        util.set_real(data, 4, y)
        util.set_real(data, 8, z)
        with self._lock:
            self._client.db_write(self.db, TARGET_X, data)
        self._pulse(BIT_MOVE)

    # ---------- status ----------
    def read_status(self) -> PLCStatus:
        with self._lock:
            data = self._client.db_read(self.db, STS_BYTE, DB_SIZE - STS_BYTE)
        off = STS_BYTE  # positions in `data` are relative to STS_BYTE
        return PLCStatus(
            running=util.get_bool(data, 0, BIT_RUNNING),
            estop=util.get_bool(data, 0, BIT_ESTOP_ACTIVE),
            busy=util.get_bool(data, 0, BIT_BUSY),
            error=util.get_bool(data, 0, BIT_ERROR),
            x=util.get_real(data, ACTUAL_X - off),
            y=util.get_real(data, ACTUAL_Y - off),
            z=util.get_real(data, ACTUAL_Z - off),
            heartbeat=util.get_int(data, HEARTBEAT - off),
        )


# ---------- quick manual test:  .venv\Scripts\python.exe plc_comm.py ----------
if __name__ == "__main__":
    plc = PLCClient()
    if not plc.connect():
        raise SystemExit("Check the IP, Ethernet cable, PUT/GET access and that the laptop is on the PLC subnet.")
    print("Connected. CPU state:", plc.cpu_state())
    try:
        plc.send_target(100.0, 50.0, 20.0)
        print("Sent target X=100, Y=50, Z=20")
        for _ in range(5):
            print(plc.read_status())
            time.sleep(1)
    finally:
        plc.disconnect()
        print("Disconnected.")
