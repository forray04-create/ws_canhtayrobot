"""Speeds and step sizes; survive a restart."""
from PySide6.QtCore import QTimer

from common.storage import JsonFile
from gui.controller import Controller
from robot.pack_planner import PackPlanner

SPEED_KEYS = ("HomeSpeed", "JointSpeed", "PathSpeed", "SlowSpeed", "XyzSpeed")  # spin<key> + sld<key> in the .ui


class SpeedSettings(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.axis_speed = {}  # joint id -> deg/s confirmed by the firmware
        self.file = JsonFile("robot_speed.json")  # speeds and approach height
        self.save_timer = QTimer()  # a dragged slider changes the value many times
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(500)
        self.save_timer.timeout.connect(self.save)

    def wire(self):
        u = self.ui
        for key in SPEED_KEYS:
            spin, slider = getattr(u, f"spin{key}"), getattr(u, f"sld{key}")
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(lambda v, s=slider: s.setValue(round(v)))
        for spin in [getattr(u, f"spin{key}") for key in SPEED_KEYS] + [u.spinPathStep, u.spinLift, u.spinXyzStep]:
            spin.valueChanged.connect(self.on_changed)

    def spins(self):
        u = self.ui
        return {**{key: getattr(u, f"spin{key}") for key in SPEED_KEYS}, "PathStep": u.spinPathStep, "Lift": u.spinLift,
                "XyzStep": u.spinXyzStep}

    def load(self):
        try:
            saved = self.file.read()
            for key, spin in self.spins().items():
                spin.setValue(float(saved.get(key, spin.value())))  # clamped to the range in the .ui
        except (OSError, ValueError, TypeError, AttributeError):
            pass  # keep the defaults of the .ui
        for key in SPEED_KEYS:
            getattr(self.ui, f"sld{key}").setValue(round(getattr(self.ui, f"spin{key}").value()))

    def save(self):
        self.file.write({k: s.value() for k, s in self.spins().items()})

    def on_changed(self, *_):
        self.save_timer.start()
        self.panel.auto.refresh_route()

    def send_joint_speed(self):
        """Before every move: SPEED for each joint whose confirmed speed is different."""
        want = self.ui.spinJointSpeed.value()
        for j in range(1, 5):
            if self.axis_speed.get(j) != want:
                self.panel.link.send(f"SPEED {j} {want:.2f}", echo=False)

    def planner(self) -> PackPlanner:
        """Route planner with the present speeds."""
        u = self.ui
        return PackPlanner(self.arm, u.spinPathStep.value(), u.spinPathSpeed.value(), u.spinSlowSpeed.value(),
                           u.spinJointSpeed.value())
