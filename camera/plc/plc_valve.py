"""Valve control through a Siemens S7-1200 PLC (S7 protocol over Ethernet, python-snap7).

Data block "Data_signal transmission" [DB5]:
    Name        Offset   Direction    Meaning
    Cmd_Van     0.0      PC -> PLC    True = open the valve, False = close it (level, not a pulse)
    TT_Van      0.1      PLC -> PC    valve state, True = open
    DATA_CB     0.2      PLC -> PC    object sensor, True = object present (hold it >= 0.3 s)
    TT_RUN      0.3      PC -> PLC    True = robot running, False = stopped (level)
    CMD_FAULT   0.4      PC -> PLC    True as long as the robot is in fault (level)
    TT_FAULT    0.5      PLC -> PC    fault reported by the PLC

The PLC program must only READ Cmd_Van, TT_RUN and CMD_FAULT. TT_RUN is for display, not for safety.

Required in TIA Portal:
  - DB5 > Properties > Attributes: untick "Optimized block access".
  - PLC > Properties > Protection & Security > Connection mechanisms:
    tick "Permit access with PUT/GET communication from remote partner".

All six bits share byte 0, so commands are written as single bits. Writing the whole byte back
could overwrite TT_Van / DATA_CB / TT_FAULT with old values.
"""
import queue
import time
from dataclasses import dataclass

import snap7
from PySide6.QtCore import QThread, Signal
from snap7.type import Area, Parameter, WordLen
from snap7.util import get_bool

from common.rate_meter import RateMeter

RACK, SLOT, TCP_PORT = 0, 1, 102  # S7-1200: rack 0, slot 1
DB_NUMBER = 5
BIT_CMD, BIT_STATE, BIT_SENSOR, BIT_RUN, BIT_CMD_FAULT, BIT_FAULT = range(6)  # all in byte 0

POLL_S = 0.1
RECV_TIMEOUT_MS = 2000


@dataclass(frozen=True)
class ValveStatus:
    cmd: bool
    is_open: bool
    fault: bool              # TT_FAULT
    sensor: bool = False     # DATA_CB
    run: bool = False        # TT_RUN, read back
    cmd_fault: bool = False  # CMD_FAULT, read back


class PlcValveThread(QThread):
    """Owns the PLC connection. The valve is written only by set_valve().

    TT_RUN / CMD_FAULT are kept equal to the last set_robot() call: they are written whenever the
    PLC holds another value, so they are also right after a reconnect or a PLC restart.

    The thread ends when the connection is lost, which also drops any queued command, so an old
    command cannot reach the valve after a reconnect.
    """
    connected = Signal()
    status = Signal(object)  # ValveStatus
    failed = Signal(str)

    def __init__(self, ip: str, port: int = TCP_PORT):
        super().__init__()
        self.ip, self.port = ip, port
        self.running = True
        self.rate = RateMeter()
        self.commands = queue.Queue()
        self.robot = (False, None)  # wanted (TT_RUN, CMD_FAULT); None = unknown, leave the bit alone

    # ---------- called from the GUI thread ----------
    def set_valve(self, open_: bool):
        self.commands.put(open_)

    def set_robot(self, run: bool, fault):
        self.robot = (run, fault)

    def stop(self):
        self.running = False

    # ---------- worker thread ----------
    @staticmethod
    def write_bit(client, bit: int, value: bool):
        client.write_area(Area.DB, DB_NUMBER, bit, bytearray([value]), WordLen.Bit)

    def sync_robot(self, client, data):
        for bit, want in zip((BIT_RUN, BIT_CMD_FAULT), self.robot):
            if want is not None and get_bool(data, 0, bit) != want:
                self.write_bit(client, bit, want)

    def run(self):
        client = snap7.client.Client()
        try:
            client.set_param(Parameter.RecvTimeout, RECV_TIMEOUT_MS)
            client.connect(self.ip, RACK, SLOT, self.port)
            announced = False
            while self.running:
                t0 = time.perf_counter()
                data = client.db_read(DB_NUMBER, 0, 1)
                self.rate.tick(time.perf_counter() - t0)
                if not announced:  # only after DB5 was really readable
                    announced = True
                    self.connected.emit()
                self.status.emit(ValveStatus(
                    cmd=get_bool(data, 0, BIT_CMD),
                    is_open=get_bool(data, 0, BIT_STATE),
                    fault=get_bool(data, 0, BIT_FAULT),
                    sensor=get_bool(data, 0, BIT_SENSOR),
                    run=get_bool(data, 0, BIT_RUN),
                    cmd_fault=get_bool(data, 0, BIT_CMD_FAULT)))
                self.sync_robot(client, data)
                try:
                    open_ = self.commands.get(timeout=POLL_S)
                except queue.Empty:
                    continue
                if self.running:
                    self.write_bit(client, BIT_CMD, open_)
            self.write_bit(client, BIT_RUN, False)  # normal disconnect: nobody updates it any more
        except Exception as exc:  # snap7 / socket errors
            if self.running:
                self.failed.emit(str(exc))
        finally:
            try:
                client.disconnect()
            except Exception:
                pass
