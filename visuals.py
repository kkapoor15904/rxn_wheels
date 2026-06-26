import sys

import numpy as np
from PySide6 import QtCore
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from vispy import scene
from vispy.geometry import create_cube
from vispy.visuals.transforms import MatrixTransform

from tuning import ReactionWheelSimulation
from utils import rot

SIM_DT = 1e-3
TIMER_MS = 30
STEPS_PER_TICK = max(1, int(round(TIMER_MS / 1000 / SIM_DT)))


class VispyCanvas(scene.SceneCanvas):
    def __init__(self, parent=None):
        scene.SceneCanvas.__init__(
            self, keys=None, parent=parent, size=(600, 600), bgcolor="black"
        )
        self.unfreeze()

        self.view = self.central_widget.add_view()
        self.view.camera = scene.cameras.ArcballCamera(fov=45)
        self.view.camera.distance = 4

        vertices, filled_faces, _outline = create_cube()
        self.mesh = scene.visuals.Mesh(
            vertices=vertices["position"],
            faces=filled_faces,
            color=(0.2, 0.7, 1, 0.7),
            shading="smooth",
        )
        self.view.add(self.mesh)
        scene.visuals.XYZAxis(parent=self.view.scene)

        self._orientation = np.eye(3)
        self.mesh.transform = MatrixTransform()
        self.reset_orientation()

        self.freeze()

    def reset_orientation(self):
        self._orientation = np.eye(3)
        matrix = np.eye(4)
        matrix[:3, :3] = self._orientation
        self.mesh.transform.matrix = matrix

    def apply_wheel_motion(self, omega, dt):
        delta_rotation = (
            rot(omega[0] * dt, [1, 0, 0])
            @ rot(omega[1] * dt, [0, 1, 0])
            @ rot(omega[2] * dt, [0, 0, 1])
        )
        self._orientation = delta_rotation @ self._orientation
        matrix = np.eye(4)
        matrix[:3, :3] = self._orientation
        self.mesh.transform.matrix = matrix
        self.update()


class Sidebar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        setpoint_form = QFormLayout()
        self.setpoint_x = QDoubleSpinBox()
        self.setpoint_y = QDoubleSpinBox()
        self.setpoint_z = QDoubleSpinBox()
        for field, value in zip(
            (self.setpoint_x, self.setpoint_y, self.setpoint_z),
            (0.1, 0.2, 0.3),
        ):
            field.setRange(-1000.0, 1000.0)
            field.setDecimals(6)
            field.setSingleStep(0.1)
            field.setValue(value)
        setpoint_form.addRow("ωx (rad/s)", self.setpoint_x)
        setpoint_form.addRow("ωy (rad/s)", self.setpoint_y)
        setpoint_form.addRow("ωz (rad/s)", self.setpoint_z)

        self.status = QLabel("Simulation stopped")
        self.status.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.status.setFrameStyle(QFrame.Shape.Panel | QFrame.Shadow.Sunken)
        self.status.setStyleSheet("padding:5px;")
        self.status.setWordWrap(True)

        self.start_button = QPushButton("Start Simulation")
        self.stop_button = QPushButton("Stop Simulation")
        self.stop_button.setEnabled(False)

        layout.addLayout(setpoint_form)
        layout.addSpacing(10)
        layout.addWidget(self.status)
        layout.addSpacing(10)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        layout.addStretch()

    def setpoint_fields(self):
        return self.setpoint_x, self.setpoint_y, self.setpoint_z

    def read_setpoints(self):
        return np.array(
            [field.value() for field in self.setpoint_fields()],
            dtype=float,
        )

    def set_controls_enabled(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        for field in self.setpoint_fields():
            field.setEnabled(not running)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Simulation GUI")

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        hlayout = QHBoxLayout(central_widget)
        hlayout.setContentsMargins(0, 0, 0, 0)

        self.sidebar = Sidebar()
        self.sidebar.setFixedWidth(220)
        hlayout.addWidget(self.sidebar)

        self.canvas = VispyCanvas(parent=central_widget)
        hlayout.addWidget(self.canvas.native, stretch=1)

        self.simulation = None
        self.simulation_running = False
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.simulate_step)

        self.sidebar.start_button.clicked.connect(self.start_simulation)
        self.sidebar.stop_button.clicked.connect(self.stop_simulation)

    def on_compute(self, t, state, _state_derivative, _controller_output):
        omega = state[:3]
        self.canvas.apply_wheel_motion(omega, SIM_DT)
        self.sidebar.status.setText(
            f"Simulation running\n"
            f"t = {t:.2f} s\n"
            f"ω = ({omega[0]:.3f}, {omega[1]:.3f}, {omega[2]:.3f}) rad/s"
        )

    def start_simulation(self):
        if self.simulation_running:
            return

        setpoint = self.sidebar.read_setpoints()
        self.canvas.reset_orientation()
        self.simulation = ReactionWheelSimulation(setpoint, t0=0.0, dt=SIM_DT)
        self.simulation_running = True
        self.sidebar.set_controls_enabled(True)
        self.timer.start(TIMER_MS)

    def stop_simulation(self):
        if not self.simulation_running:
            return

        self.simulation_running = False
        self.timer.stop()
        self.simulation = None
        self.sidebar.set_controls_enabled(False)
        self.sidebar.status.setText("Simulation stopped")

    def simulate_step(self):
        if self.simulation is None:
            return

        for _ in range(STEPS_PER_TICK):
            result = self.simulation.step()
            if result is None:
                return

            t, state, state_derivative, controller_output = result
            self.on_compute(t, state, state_derivative, controller_output)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(900, 600)
    win.show()
    sys.exit(app.exec())
