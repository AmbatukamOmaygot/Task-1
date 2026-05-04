import sys
import json
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvas
from matplotlib.figure import Figure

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
        self.vertices = []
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
                self.vertices.append((x, y, z))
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

        if not self.elements:
            raise ValueError("В файле не найдено ни одного объекта (o/g).")

        self._compute_contacts()
        return {
            'N': len(self.elements),
            'S_ext': self.S_ext,
            'S_contact': self.S_contact,
            'element_names': self.element_names,
            'vertices': self.vertices,
            'elements': self.elements
        }

    def _face_area(self, vert_indices):
        n = len(vert_indices)
        if n < 3:
            return 0.0
        coords = [self.vertices[i] for i in vert_indices]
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
                coords = [self.vertices[vi] for vi in vert_indices]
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


class ThermalModel:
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

        self.init_temp_from_file = np.array(config_data.get('temps', [300.0]*self.N))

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
    error_signal = Signal(str)

    def __init__(self, model, t_eval, initial_temp):
        super().__init__()
        self.model = model
        self.t_eval = t_eval
        self.initial_temp = initial_temp
        self.solution = None

    def run(self):
        try:
            sol = odeint(self.model.rhs, self.initial_temp, self.t_eval)
            self.solution = sol.T
            self.update_plot.emit(self.t_eval, self.solution)
            self.finished_signal.emit()
        except Exception as e:
            self.error_signal.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Тепловой расчёт")
        self.setMinimumSize(1000, 700)

        self.model_data = None
        self.config_data = None
        self.thermal_model = None
        self.simulation_thread = None
        self.window_thread = None


        self.dt = 1.0                   # шаг по временb
        self.base_pts = 10              # количество точек при speed = 1
        self.window_pts = self.base_pts  # текущее количество точек в окне
        self.step_pts = self.window_pts // 2 
        self.window_t = []                
        self.window_T = []                
        self.current_t_start = 0.0

        self._create_menu()
        self._create_central_widget()
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Готов")

    def _create_menu(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("Загрузка файла")
        load_obj_action = file_menu.addAction("Загрузить модель")
        load_obj_action.triggered.connect(self.load_obj)
        load_config_action = file_menu.addAction("Загрузить конфигурацию")
        load_config_action.triggered.connect(self.load_config)

    def _create_central_widget(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        info_layout = QHBoxLayout()
        self.obj_label = QLabel("Модель не загружена")
        self.config_label = QLabel("Конфигурация не загружена")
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

        self.run_button = QPushButton("Выполнить расчёт")
        self.run_button.clicked.connect(self.run_simulation)
        form.addRow(self.run_button)

        main_layout.addWidget(param_group)

        # График Matplotlib
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvas(self.figure)
        main_layout.addWidget(self.canvas, 1)

        # Кнопка сохранения CSV
        self.save_button = QPushButton("Сохранить результаты в CSV")
        self.save_button.clicked.connect(self.save_csv)
        self.save_button.setEnabled(False)
        main_layout.addWidget(self.save_button)

        # Прогресс-бар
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
                self.config_label.setText(f"Конфиг: {fname.split('/')[-1]}")
                self.statusBar.showMessage(f"Загружен конфиг: {fname}")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить JSON:\n{str(e)}")

    def run_simulation(self):
        if self.model_data is None or self.config_data is None:
            QMessageBox.warning(self, "Предупреждение", "Необходимо загрузить модель и конфигурацию.")
            return
        if self.model_data['N'] != self.config_data['N']:
            QMessageBox.critical(self, "Ошибка", "Число элементов не совпадает.")
            return

        self.thermal_model = ThermalModel(self.model_data, self.config_data)

        # Начальные условия
        if self.ic_combo.currentIndex() == 0:
            T0 = self.thermal_model.init_temp_from_file
        else:
            try:
                T0 = self.thermal_model.stationary_solution()
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Стационарное решение не получено:\n{str(e)}")
                return

        if self.infinite_check.isChecked():
            self.start_infinite_mode(T0)
        else:
            self.start_finite_mode(T0)

    def start_finite_mode(self, T0):
        t_max = self.time_spin.value()

        t_eval = np.linspace(0, t_max, 500)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.run_button.setEnabled(False)

        self.simulation_thread = FiniteSimulationThread(self.thermal_model, t_eval, T0)
        self.simulation_thread.update_plot.connect(self.update_plot)
        self.simulation_thread.finished_signal.connect(self.on_finite_finished)
        self.simulation_thread.error_signal.connect(self.on_simulation_error)
        self.simulation_thread.start()

    def on_finite_finished(self):
        self.progress.setVisible(False)
        self.run_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.statusBar.showMessage("Расчёт завершён")

    def start_infinite_mode(self, T0):
        speed = self.speed_spin.value()
        self.window_pts = max(2, int(self.base_pts * speed))
        self.step_pts = self.window_pts // 2

        self.current_t_start = 0.0
        current_t_end = self.current_t_start + (self.window_pts - 1) * self.dt
        t_eval = np.arange(self.current_t_start, current_t_end + self.dt/2, self.dt)

        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.run_button.setEnabled(False)

        self.window_thread = FiniteSimulationThread(self.thermal_model, t_eval, T0)
        self.window_thread.update_plot.connect(self.on_window_plot)
        self.window_thread.finished_signal.connect(self.on_window_finished)
        self.window_thread.error_signal.connect(self.on_simulation_error)
        self.window_thread.start()

    def on_window_plot(self, t, T):
        self.window_t = t
        self.window_T = T
        self.update_window_plot()

    def update_window_plot(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        for i in range(self.thermal_model.N):
            ax.plot(self.window_t, self.window_T[i], label=f"Элемент {i+1}")
        ax.set_xlabel("Время (с)")
        ax.set_ylabel("Температура (K)")
        ax.legend()
        self.canvas.draw()

    def on_window_finished(self):
        speed = self.speed_spin.value()
        self.window_pts = max(2, int(self.base_pts * speed))
        self.step_pts = self.window_pts // 2

        t_next = self.current_t_start + self.step_pts * self.dt
        idx = np.argmin(np.abs(np.array(self.window_t) - t_next))
        T_next = self.window_T[:, idx]

        self.current_t_start = t_next
        current_t_end = self.current_t_start + (self.window_pts - 1) * self.dt
        t_eval = np.arange(self.current_t_start, current_t_end + self.dt/2, self.dt)

        self.window_thread = FiniteSimulationThread(self.thermal_model, t_eval, T_next)
        self.window_thread.update_plot.connect(self.on_window_plot)
        self.window_thread.finished_signal.connect(self.on_window_finished)
        self.window_thread.error_signal.connect(self.on_simulation_error)
        self.window_thread.start()

    def on_simulation_error(self, msg):
        self.progress.setVisible(False)
        self.run_button.setEnabled(True)
        QMessageBox.critical(self, "Ошибка расчёта", msg)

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
        if self.simulation_thread is None or self.simulation_thread.solution is None:
            return
        fname, _ = QFileDialog.getSaveFileName(self, "Сохранить CSV", "", "CSV files (*.csv)")
        if fname:
            t = self.simulation_thread.t_eval
            T = self.simulation_thread.solution
            header = "t," + ",".join([f"T{i+1}" for i in range(self.thermal_model.N)])
            data = np.column_stack((t, T.T))
            np.savetxt(fname, data, delimiter=",", header=header, comments='')
            QMessageBox.information(self, "Сохранение", "Файл успешно сохранён")

    def closeEvent(self, event):
        if self.window_thread and self.window_thread.isRunning():
            self.window_thread.terminate()
            self.window_thread.wait()
        if self.simulation_thread and self.simulation_thread.isRunning():
            self.simulation_thread.terminate()
            self.simulation_thread.wait()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
