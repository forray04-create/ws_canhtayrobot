"""Base of all classes that serve one part of the window."""

HOME_POSE_CMD = "GOTO ALL 0 0 -90 0"  # = DEF_OFFSET in firmware (pose right after HOME)
MAP_SAMPLES = 5                       # camera positions averaged for one belt/robot pair (about 1 s)
MAP_REPLY_S = 2.0                     # the [XYZ] reply must arrive within this time
# USB noise can destroy any firmware line, also "[PATH] DONE". So the end of a path is also checked by
# asking: while a path runs the firmware answers "WP LIST" with [BUSY], afterwards with the points.
PATH_PROBE = "WP LIST"
BOX_STEPS = {"check": "XEM HỘP", "follow": "TÌM HỘP", "off": None, "cells": "TÌM Ô"}  # by BoxReference.mode


class Controller:
    """Owns its own state. Reaches the others through self.panel, for example self.panel.link.send()."""

    def __init__(self, panel):
        self.panel, self.ui, self.arm = panel, panel.ui, panel.arm

    def wire(self):
        """Connects the widgets; called once when all controllers exist."""

    def log(self, msg: str):
        self.panel.log(msg)

    def set_status(self, text: str, color: str):
        self.panel.set_status(text, color)

    def confirm(self, title: str, text: str) -> bool:
        return self.panel.confirm(title, text)
