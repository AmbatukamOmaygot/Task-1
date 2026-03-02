import sys
import json
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.figure import Figure
import os

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QDoubleSpinBox, QComboBox,
    QCheckBox, QMessageBox, QGroupBox, QFormLayout, QProgressBar,
    QStatusBar
)
from PyQt6.QtCore import QThread, Signal, QTimer, Qt

C0 = 5.67


class OBJParser:
    def __init__(self, filename):
        self.filename = filename
        self.knods = []
        self.elements = []
        self.element_names = []

    def parse(self):
        with open(self.filename, 'r') as f:
            lines = f.readlines()

        current_faces = []
        current_name = "Unnamed"

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if parts[0] == 'v':
                x, y, z = map(float, parts[1:4])
                self.knods.append((x, y, z))
            elif parts[0] in ('o', 'g'):
                if current_faces:
                    self.elements.append(current_faces)
                    self.element_names.append(current_name)
                current_faces = []
                current_name = parts[1] if len(parts) > 1 else f"Element_{len(self.elements)+1}"
            elif parts[0] == 'f':
                face_verts = [int(p.split('/')[0]) - 1 for p in parts[1:]]
                area = self._face_area(face_verts)
                current_faces.append((face_verts, area))

        if current_faces:
            self.elements.append(current_faces)
            self.element_names.append(current_name)

        self._compute_contacts()
        return {
            'N': len(self.elements),
            'S_ext': self.S_ext,
            'S_contact': self.S_contact,
            'element_names': self.element_names,
            'knods': self.knods,
            'elements': self.elements
        }

    def _face_area(self, vert_indices):
        n = len(vert_indices)
        if n < 3:
            return 0.0
        coords = [self.knods[i] for i in vert_indices]
        total = 0.0
        for i in range(1, n-1):
            total += self._triangle_area(coords[0], coords[i], coords[i+1])
        return total

    def _triangle_area(self, p1, p2, p3):
        a = np.array(p2) - np.array(p1)
        b = np.array(p3) - np.array(p1)
        return 0.5 * np.linalg.norm(np.cross(a, b))

    def _compute_contacts(self):
        tolerance = 6
        face_map = {}

        for ei, faces in enumerate(self.elements):
            for fi, (vert_indices, area) in enumerate(faces):
                coords = [self.knods[vi] for vi in vert_indices]
                rounded = frozenset(tuple(round(c, tolerance) for c in coord) for coord in coords)
                face_map.setdefault(rounded, []).append((ei, fi, area))

        N = len(self.elements)
        self.S_contact = np.zeros((N, N))
        contact_face = [[False] * len(self.elements[ei]) for ei in range(N)]

        for key, items in face_map.items():
            if len(items) == 2:
                i, fi, area_i = items[0]
                j, fj, area_j = items[1]
                area = (area_i + area_j) / 2.0
                self.S_contact[i, j] += area
                self.S_contact[j, i] += area
                contact_face[i][fi] = True
                contact_face[j][fj] = True

        self.S_ext = np.zeros(N)
        for ei, faces in enumerate(self.elements):
            total = 0.0
            for fi, (_, area) in enumerate(faces):
                if not contact_face[ei][fi]:
                    total += area
            self.S_ext[ei] = total


class Model:
    def __init__(self, model_data, config_data):
        self.N = model_data['N']
        self.S_ext = model_data['S_ext']
        self.S_contact = model_data['S_contact']
        self.c = np.array(config_data['c'])
        self.epsilon = np.array(config_data['epsilon'])

        self.lambda_mat = np.zeros((self.N, self.N))
        for key, val in config_data['lambda'].items():
            i, j = int(key[0])-1, int(key[1])-1
            self.lambda_mat[i, j] = val
            self.lambda_mat[j, i] = val

        self.k = self.lambda_mat * self.S_contact

        self.Q_R_funcs = []
        for q in config_data['Q_R']:
            self.Q_R_funcs.append(self._make_q_func(q))

        self.init_temp_from_file = np.array(config_data.get('temps'))

    def _make_q_func(self, q_desc):
        typ = q_desc['type']
        if typ == 'constant':
            return lambda t: q_desc['value']
        elif typ == 'sine':
            A = q_desc.get('amplitude', 1.0)
            offset = q_desc.get('offset', 0.0)
            omega = q_desc.get('omega', 1.0)
            return lambda t: A * (offset + np.sin(omega * t))
        else:
            return lambda t: 0.0

    def rhs(self, T, t):
        dTdt = np.zeros(self.N)

        for i in range(self.N):
            for j in range(self.N):
                if j > i and self.k[i, j] != 0:
                    q = self.k[i, j] * (T[j] - T[i])
                    dTdt[i] += q / self.c[i]
                    dTdt[j] -= q / self.c[j]

        for i in range(self.N):
            q_rad = - self.epsilon[i] * self.S_ext[i] * C0 * (T[i]/100.0)**4
            q_source = self.Q_R_funcs[i](t)
            dTdt[i] += (q_rad + q_source) / self.c[i]

        return dTdt

    def stationary_solution(self, guess=None):
        if guess is None:
            guess = np.ones(self.N) * 300.0
        sol = fsolve(lambda T: self.rhs(T, 0), guess)
        return sol


class FiniteSimulationThread(QThread):
    update_plot = Signal(np.ndarray, np.ndarray)
    finished_signal = Signal()

    def __init__(self, model, t_mas, initial_temp):
        super().__init__()
        self.model = model
        self.t_mas = t_mas
        self.initial_temp = initial_temp
        self.solution = None

    def run(self):
        sol = odeint(self.model.rhs, self.initial_temp, self.t_mas)
        self.solution = sol.T
        self.update_plot.emit(self.t_mas, self.solution)
        self.finished_signal.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Расчет")
        self.setMinimumSize(1000, 700)

        self.model_data = None
        self.config_data = None
        self.model = None
        self.thread = None
        self.inf_timer = None
        self.time_inf = 0.0
        self.T_inf = None
        self.t_hist = []
        self.T_hist = []

        self._create_central_widget()
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Готов")

    def _create_central_widget(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        info_layout = QHBoxLayout()

        self.load_obj_button = QPushButton("Загрузить модель")
        self.load_obj_button.clicked.connect(self.load_obj)
        info_layout.addWidget(self.load_obj_button)

        self.load_config_button = QPushButton("Загрузить конфигурацию")
        self.load_config_button.clicked.connect(self.load_config)
        info_layout.addWidget(self.load_config_button)

        self.obj_label = QLabel("Модель: не загружена")
        self.config_label = QLabel("Конфигурация: не загружена")
        info_layout.addWidget(self.obj_label)
        info_layout.addWidget(self.config_label)

        info_layout.addStretch()

        self.exit_button = QPushButton("Выход")
        self.exit_button.clicked.connect(self.close)
        info_layout.addWidget(self.exit_button)

        main_layout.addLayout(info_layout)

        param_group = QGroupBox("Параметры расчёта")
        form = QFormLayout(param_group)

        self.time_spin = QDoubleSpinBox()
        self.time_spin.setRange(0, 1e6)
        self.time_spin.setValue(100.0)
        self.time_spin.setSuffix(" с")
        form.addRow("Длина отрезка по времени:", self.time_spin)

        self.infinite_check = QCheckBox("Бесконечный расчет")
        self.infinite_check.toggled.connect(self.on_infinite_toggled)
        form.addRow(self.infinite_check)

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.1, 100)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSuffix(" x")
        self.speed_spin.setToolTip("Множитель скорости модельного времени")
        form.addRow("Скорость бесконечного расчета:", self.speed_spin)

        self.ic_combo = QComboBox()
        self.ic_combo.addItems(["Из конфигурации", "Стационарное решение"])
        form.addRow("Начальные условия:", self.ic_combo)

        self.run_button = QPushButton("Запуск расчетов")
        self.run_button.clicked.connect(self.run_simulation)
        form.addRow(self.run_button)

        main_layout.addWidget(param_group)

        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvas(self.figure)
        main_layout.addWidget(self.canvas, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        main_layout.addWidget(self.progress)

    def on_infinite_toggled(self, checked):
        self.time_spin.setEnabled(not checked)
        self.speed_spin.setEnabled(checked)

    def load_obj(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Выберите OBJ файл", "", "OBJ files (*.obj)")
        if fname:
            try:
                parser = OBJParser(fname)
                self.model_data = parser.parse()
                self.obj_label.setText(f"Модель: {fname.split('/')[-1]} ({self.model_data['N']} элементов)")
                self.statusBar.showMessage(f"Загружена модель: {fname}")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить модель:\n{str(e)}")

    def load_config(self):
        fname, _ = QFileDialog.getOpenFileName(self, "Выберите JSON конфигурацию", "", "JSON files (*.json)")
        if fname:
            try:
                with open(fname, 'r', encoding='utf-8') as f:
                    self.config_data = json.load(f)
                self.config_label.setText(f"Конфигурация: {fname.split('/')[-1]}")
                self.statusBar.showMessage(f"Загружена конфигурация: {fname}")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить JSON:\n{str(e)}")

    def run_simulation(self):
        if self.model_data is None or self.config_data is None:
            QMessageBox.warning(self, "Предупреждение", "Необходимо загрузить модель и конфигурацию.")
            return
        if self.model_data['N'] != self.config_data['N']:
            QMessageBox.critical(self, "Ошибка", "Число элементов не совпадает.")
            return

        self.model = Model(self.model_data, self.config_data)

        if self.ic_combo.currentIndex() == 0:
            T0 = self.model.init_temp_from_file
        else:
            T0 = self.model.stationary_solution()

        if self.infinite_check.isChecked():
            self.start_infinite_mode(T0)
        else:
            self.start_finite_mode(T0)

    def start_finite_mode(self, T0):
        t_max = self.time_spin.value()
        if t_max <= 0:
            QMessageBox.warning(self, "Предупреждение", "Время должно быть положительным.")
            return

        t_mas = np.linspace(0, t_max, 500)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.run_button.setEnabled(False)

        self.thread = FiniteSimulationThread(self.model, t_mas, T0)
        self.thread.update_plot.connect(self.update_plot)
        self.thread.finished_signal.connect(self.on_finite_finished)
        self.thread.start()

    def on_finite_finished(self):
        self.progress.setVisible(False)
        self.run_button.setEnabled(True)
        self.statusBar.showMessage("Расчёт завершён")
        self.save_csv()

    def start_infinite_mode(self, T0):
        self.time_inf = 0.0
        self.T_inf = T0.copy()
        self.t_hist = [0.0]
        self.T_hist = [T0.copy()]

        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("Время (с)")
        self.ax.set_ylabel("Температура (K)")
        self.ax.set_title("Температуры элементов (бесконечный режим)")
        self.lines = []
        for i in range(self.model.N):
            line, = self.ax.plot([], [], label=f"Элемент {i+1}")
            self.lines.append(line)
        self.ax.legend()
        self.canvas.draw()

        self.inf_timer = QTimer()
        self.inf_timer.timeout.connect(self.infinite_step)
        self.inf_timer.start(100)
        self.run_button.setEnabled(False)
        self.statusBar.showMessage("Бесконечный режим запущен")

    def infinite_step(self):
        if self.model is None:
            return

        speed = self.speed_spin.value()
        dt_real = 0.1
        dt_model = dt_real * speed

        t_span = np.linspace(self.time_inf, self.time_inf + dt_model, 10)
        sol_segment = odeint(self.model.rhs, self.T_inf, t_span)

        if sol_segment.ndim == 1:
            sol_segment = sol_segment.reshape(-1, 1)

        new_t = t_span[1:]
        new_T = sol_segment[1:].T

        for i in range(len(new_t)):
            self.t_hist.append(new_t[i])
            self.T_hist.append(new_T[:, i])

        self.time_inf = new_t[-1]
        self.T_inf = new_T[:, -1]

        for i, line in enumerate(self.lines):
            line.set_data(self.t_hist, [t[i] for t in self.T_hist])

        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw()

    def stop_infinite_mode(self, message=None):
        if self.inf_timer:
            self.inf_timer.stop()
            self.inf_timer = None
        self.run_button.setEnabled(True)
        if message:
            QMessageBox.critical(self, "Ошибка бесконечного режима", message)

    def update_plot(self, t, T):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        for i in range(T.shape[0]):
            ax.plot(t, T[i], label=f"Элемент {i+1}")
        ax.set_xlabel("Время (с)")
        ax.set_ylabel("Температура (K)")
        ax.legend()
        self.canvas.draw()

    def save_csv(self):
        if self.thread is None or self.thread.solution is None:
            return

        target_dir = r"C:\Users\mikha\Питончик"
        os.makedirs(target_dir, exist_ok=True)

        filename = os.path.join(target_dir, "results.csv")

        t = self.thread.t_mas
        T = self.thread.solution
        header = "t," + ",".join([f"T{i+1}" for i in range(self.model.N)])
        data = np.column_stack((t, T.T))
        np.savetxt(filename, data, delimiter=",", header=header, comments='')

        self.statusBar.showMessage(f"Результаты сохранены в {filename}")

    def closeEvent(self, event):
        if self.thread and self.thread.isRunning():
            self.thread.terminate()
            self.thread.wait()
        if self.inf_timer:
            self.inf_timer.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())