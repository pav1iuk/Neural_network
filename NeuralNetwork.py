import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, Canvas
import numpy as np
import threading

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # Ініціалізація ваг
        # Використовуємо трохи менший розкид для стабільності
        self.W1 = np.random.randn(input_size + 1, hidden_size) * 0.05
        self.W2 = np.random.randn(hidden_size + 1, output_size) * 0.05

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.a1 = None  # Вихід прихованого шару (після активації)
        self.z1 = None  # Сума прихованого шару (до активації)
        self.a2 = None  # Вихід вихідного шару

    # --- Функції активації та їх похідні ---

    def _activate(self, x, func_name):
        if func_name == "Сигмоїда":
            # clip запобігає переповненню exp
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        elif func_name == "Ле-Кана":
            # Гіперболічний тангенс (стандарт для Ле-Кана)
            return np.tanh(x)
        elif func_name == "Логарифмічна":
            # y = ln(x + sqrt(x^2 + 1))
            return np.log(x + np.sqrt(np.square(x) + 1))
        else:  # Лінійна
            return x

    def _derivative(self, x, func_name, is_output_layer=False):
        # Важливо: x тут - це вже активоване значення (a), крім випадку логарифмічної/лінійної,
        # де іноді зручніше використовувати суму.
        # Але для уніфікації в бекпропі ми часто використовуємо вихід.

        if func_name == "Сигмоїда":
            return x * (1 - x)
        elif func_name == "Ле-Кана":
            return 1 - np.square(x)
        elif func_name == "Логарифмічна":
            # Похідна по аргументу суми: 1 / sqrt(S^2 + 1).
            # Якщо x = ln(S + sqrt(S^2+1)), то d/dS = 1/sqrt(S^2+1).
            # Але ми маємо 'x' як вихід. S = sinh(x).
            # Тоді похідна = 1 / sqrt(sinh(x)^2 + 1) = 1 / cosh(x).
            return 1 / np.cosh(x)
        else:  # Лінійна
            return 1

    def _add_bias(self, X):
        """Додає стовпець одиниць для нейрона зміщення"""
        if X.ndim == 1:
            return np.hstack(([1], X))
        return np.hstack((np.ones((X.shape[0], 1)), X))

    # --- Прямий прохід ---

    def forward(self, X, hidden_act_func, output_act_func):
        # 1. Вхід -> Прихований
        X_with_bias = self._add_bias(X)
        self.z1 = np.dot(X_with_bias, self.W1)
        self.a1 = self._activate(self.z1, hidden_act_func)

        # 2. Прихований -> Вихід
        a1_with_bias = self._add_bias(self.a1)
        z2 = np.dot(a1_with_bias, self.W2)
        self.a2 = self._activate(z2, output_act_func)

        return self.a2

    # --- Зворотний прохід ---

    def backward(self, X, y_true, y_pred, learning_rate, hidden_act_func, output_act_func):
        X_with_bias = self._add_bias(X)
        a1_with_bias = self._add_bias(self.a1)

        # 1. Помилка вихідного шару
        error_output = y_true - y_pred
        delta_output = error_output * self._derivative(y_pred, output_act_func, is_output_layer=True)

        # 2. Помилка прихованого шару
        # W2[1:, :] пропускає вагу зміщення при зворотному поширенні
        error_hidden = delta_output.dot(self.W2[1:, :].T)
        delta_hidden = error_hidden * self._derivative(self.a1, hidden_act_func)

        # 3. Оновлення ваг
        self.W2 += a1_with_bias.T.dot(delta_output) * learning_rate
        self.W1 += X_with_bias.T.dot(delta_hidden) * learning_rate

    def train(self, X, y, epochs, learning_rate, hidden_act, out_act, log_callback):
        for epoch in range(epochs):
            y_pred = self.forward(X, hidden_act, out_act)
            self.backward(X, y, y_pred, learning_rate, hidden_act, out_act)

            if epoch % 100 == 0 or epoch == epochs - 1:
                mse = np.mean(np.square(y - y_pred))
                log_callback(f"Епоха {epoch + 1}/{epochs}, Помилка (MSE): {mse:.6f}\n")

        log_callback("✅ Навчання завершено.\n")

#Design

class NeurosimulatorApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Нейросимулятор (Python Edition)")
        self.geometry("980x650")

        self.nn = None
        # Параметри масштабування
        self.x_min = 0
        self.x_max = 1
        self.y_min = 0
        self.y_max = 1

        # Список доступних функцій активації (як на фото)
        self.activation_options = ["Лінійна", "Сигмоїда", "Ле-Кана", "Логарифмічна"]

        self.notebook = ttk.Notebook(self)

        self.tab_design = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)
        self.tab_check = ttk.Frame(self.notebook)
        self.tab_predict = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_design, text=" Проектування мережі ")
        self.notebook.add(self.tab_train, text=" Навчання ")
        self.notebook.add(self.tab_check, text=" Перевірка ")
        self.notebook.add(self.tab_predict, text=" Прогноз ")

        self.notebook.pack(expand=True, fill="both", padx=10, pady=10)

        self._create_design_tab()
        self._create_train_tab()
        self._create_check_tab()
        self._create_predict_tab()

        # Створюємо початкову мережу
        self._create_network()

    # --- Вкладка 1: Проектування ---

    def _create_design_tab(self):
        frame = self.tab_design

        main_container = ttk.Frame(frame)
        main_container.pack(fill="both", expand=True)

        # Ліва частина: Налаштування
        settings_frame = ttk.Frame(main_container)
        settings_frame.pack(side="left", fill="y", padx=10, pady=10)

        # Права частина: Візуалізація
        viz_frame = ttk.LabelFrame(main_container, text="Графічне представлення мережі")
        viz_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        self.canvas_viz = Canvas(viz_frame, bg="black")
        self.canvas_viz.pack(fill="both", expand=True)

        # --- Налаштування ---

        # Вхідний шар
        p_in = ttk.LabelFrame(settings_frame, text="Вхідний шар")
        p_in.pack(fill="x", pady=5)
        ttk.Label(p_in, text="Кількість нейронів:").grid(row=0, column=0, padx=5, pady=5)
        self.spin_input = tk.Spinbox(p_in, from_=1, to=100, width=5)
        self.spin_input.delete(0, "end")
        self.spin_input.insert(0, "2")
        self.spin_input.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(p_in, text="Активація:").grid(row=1, column=0, padx=5, pady=5)
        self.combo_act_input = ttk.Combobox(p_in, values=self.activation_options, state="readonly")
        self.combo_act_input.set("Лінійна")
        self.combo_act_input.grid(row=1, column=1, padx=5, pady=5)

        # Приховані шари
        p_hid = ttk.LabelFrame(settings_frame, text="Приховані шари")
        p_hid.pack(fill="x", pady=5)

        ttk.Label(p_hid, text="Кількість прих. шарів:").grid(row=0, column=0, padx=5, pady=5)

        self.spin_layers = tk.Spinbox(p_hid, from_=1, to=1, width=5, state="normal")
        self.spin_layers.delete(0, "end")
        self.spin_layers.insert(0, "1")
        self.spin_layers.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(p_hid, text="Кількість нейронів:").grid(row=1, column=0, padx=5, pady=5)
        self.spin_hidden = tk.Spinbox(p_hid, from_=1, to=100, width=5)
        self.spin_hidden.delete(0, "end")
        self.spin_hidden.insert(0, "3")
        self.spin_hidden.grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(p_hid, text="Активація:").grid(row=2, column=0, padx=5, pady=5)
        self.combo_act_hidden = ttk.Combobox(p_hid, values=self.activation_options, state="readonly")
        self.combo_act_hidden.set("Сигмоїда")
        self.combo_act_hidden.grid(row=2, column=1, padx=5, pady=5)

        # Вихідний шар
        p_out = ttk.LabelFrame(settings_frame, text="Вихідний шар")
        p_out.pack(fill="x", pady=5)

        ttk.Label(p_out, text="Кількість нейронів:").grid(row=0, column=0, padx=5, pady=5)
        self.spin_output = tk.Spinbox(p_out, from_=1, to=100, width=5)
        self.spin_output.delete(0, "end")
        self.spin_output.insert(0, "1")
        self.spin_output.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(p_out, text="Активація:").grid(row=1, column=0, padx=5, pady=5)
        self.combo_act_output = ttk.Combobox(p_out, values=self.activation_options, state="readonly")
        self.combo_act_output.set("Лінійна")
        self.combo_act_output.grid(row=1, column=1, padx=5, pady=5)

        self.btn_create = ttk.Button(settings_frame, text="Створити / Оновити мережу", command=self._create_network)
        self.btn_create.pack(pady=15, fill="x")

        self.lbl_info = ttk.Label(settings_frame, text="Мережа готова", font=("Arial", 9, "italic"))
        self.lbl_info.pack(pady=5)

    def _draw_network(self, n_in, n_hid, n_out):
        self.canvas_viz.delete("all")
        w = self.canvas_viz.winfo_width()
        h = self.canvas_viz.winfo_height()
        if w < 50: w = 400  # Fallback if not rendered yet
        if h < 50: h = 300

        layer_x = [w * 0.15, w * 0.5, w * 0.85]

        def get_y(count, index):
            # Центрування нейронів по вертикалі
            step = h / (count + 1)
            return step * (index + 1)

        # Малюємо зв'язки
        for i in range(n_in):
            y1 = get_y(n_in, i)
            for j in range(n_hid):
                y2 = get_y(n_hid, j)
                self.canvas_viz.create_line(layer_x[0], y1, layer_x[1], y2, fill="gray")

        for j in range(n_hid):
            y2 = get_y(n_hid, j)
            for k in range(n_out):
                y3 = get_y(n_out, k)
                self.canvas_viz.create_line(layer_x[1], y2, layer_x[2], y3, fill="gray")

        # Малюємо нейрони
        r = 8
        for i in range(n_in):
            y = get_y(n_in, i)
            self.canvas_viz.create_oval(layer_x[0] - r, y - r, layer_x[0] + r, y + r, fill="magenta", outline="white")

        for i in range(n_hid):
            y = get_y(n_hid, i)
            self.canvas_viz.create_oval(layer_x[1] - r, y - r, layer_x[1] + r, y + r, fill="yellow", outline="white")

        for i in range(n_out):
            y = get_y(n_out, i)
            self.canvas_viz.create_oval(layer_x[2] - r, y - r, layer_x[2] + r, y + r, fill="orange", outline="white")

    # --- Вкладка 2: Навчання ---

    def _create_train_tab(self):
        frame = self.tab_train

        # Права панель (Налаштування)
        right_panel = ttk.Frame(frame)
        right_panel.pack(side="right", fill="y", padx=10, pady=10)

        grp = ttk.LabelFrame(right_panel, text="Параметри алгоритму")
        grp.pack(fill="x", pady=5)

        ttk.Label(grp, text="Швидкість (η):").grid(row=0, column=0, padx=5, pady=2)
        self.ent_lr = ttk.Entry(grp, width=8)
        self.ent_lr.insert(0, "0.01")
        self.ent_lr.grid(row=0, column=1, padx=5, pady=2)

        ttk.Label(grp, text="К-сть епох:").grid(row=1, column=0, padx=5, pady=2)
        self.ent_epochs = ttk.Entry(grp, width=8)
        self.ent_epochs.insert(0, "1000")
        self.ent_epochs.grid(row=1, column=1, padx=5, pady=2)

        self.btn_train = ttk.Button(right_panel, text="Навчити мережу", command=self._start_training)
        self.btn_train.pack(fill="x", pady=10)

        self.log_text = scrolledtext.ScrolledText(right_panel, width=30, height=15, state="disabled")
        self.log_text.pack(fill="both", expand=True)

        # Ліва панель (Дані)
        left_panel = ttk.LabelFrame(frame, text="Навчальні приклади (x1 x2 ... d1)")
        left_panel.pack(side="left", fill="both", expand=True, padx=10, pady=10)

        self.data_text = scrolledtext.ScrolledText(left_panel)
        self.data_text.pack(fill="both", expand=True)

        btn_fill = ttk.Button(left_panel, text="Заповнити (Таблиця множення)", command=self._fill_sample_data)
        btn_fill.pack(fill="x", pady=5)

    # --- Вкладка 3: Перевірка ---

    def _create_check_tab(self):
        frame = self.tab_check

        top = ttk.Frame(frame)
        top.pack(fill="x", padx=10, pady=10)

        btn_copy = ttk.Button(top, text="Скопіювати з навчальних прикладів", command=self._copy_train_data)
        btn_copy.pack(side="left", padx=5)

        btn_calc = ttk.Button(top, text="Обчислити", command=self._calc_check)
        btn_calc.pack(side="left", padx=5)

        self.check_text = scrolledtext.ScrolledText(frame)
        self.check_text.pack(fill="both", expand=True, padx=10, pady=5)

        self.lbl_error = ttk.Label(frame, text="Макс. відн. помилка: -")
        self.lbl_error.pack(anchor="w", padx=10, pady=5)

    # --- Вкладка 4: Прогноз ---

    def _create_predict_tab(self):
        frame = self.tab_predict

        top = ttk.Frame(frame)
        top.pack(fill="x", padx=10, pady=10)

        ttk.Label(top, text="Вхідні дані (x1 x2...):").pack(side="left", padx=5)
        self.ent_predict = ttk.Entry(top, width=20)
        self.ent_predict.pack(side="left", padx=5)

        btn_calc = ttk.Button(top, text="Обчислити", command=self._calc_predict)
        btn_calc.pack(side="left", padx=5)

        self.predict_text = scrolledtext.ScrolledText(frame, height=10)
        self.predict_text.pack(fill="both", expand=True, padx=10, pady=5)

    # ------------------------------------------------------------------
    # ЛОГІКА ДОДАТКУ
    # ------------------------------------------------------------------

    def _log(self, msg):
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, msg)
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def _create_network(self):
        try:
            n_in = int(self.spin_input.get())
            n_hid = int(self.spin_hidden.get())
            n_out = int(self.spin_output.get())

            self.nn = NeuralNetwork(n_in, n_hid, n_out)

            # Оновлення інформації
            total_neurons = n_in + n_hid + n_out
            self.lbl_info.config(text=f"Всього нейронів: {total_neurons}")

            # Малювання
            self.canvas_viz.after(100, lambda: self._draw_network(n_in, n_hid, n_out))
            self._log(f"Мережа створена: {n_in}-{n_hid}-{n_out}\n")

        except ValueError:
            messagebox.showerror("Помилка", "Перевірте числові поля!")

    def _fill_sample_data(self):
        # Приклад з методички (таблиця множення)
        data = """2 1 2
2 2 4
2 3 6
2 4 8
2 6 12
2 7 14
2 8 16
2 9 18
3 1 3
3 2 6
3 3 9
3 4 12
3 5 15
3 6 18
3 7 21
3 8 24
3 9 27"""
        self.data_text.delete("1.0", tk.END)
        self.data_text.insert("1.0", data)

    def _get_data_from_text(self, text_widget):
        raw_text = text_widget.get("1.0", tk.END)
        lines = raw_text.split('\n')
        matrix = []
        for line in lines:
            line = line.strip()
            if not line: continue
            # Заміна ком на крапки для дробів
            line = line.replace(',', '.')
            parts = line.split()
            try:
                nums = [float(p) for p in parts]
                if nums:
                    matrix.append(nums)
            except ValueError:
                continue  # Пропускаємо рядки з текстом (заголовки тощо)
        return np.array(matrix)

    def _normalize_data(self, data):
        # Нормалізація MinMax для стабільності (особливо для сигмоїди)
        # Зберігаємо параметри для де-нормалізації
        X = data[:, :self.nn.input_size]
        y = data[:, self.nn.input_size:]

        self.x_min = X.min(axis=0)
        self.x_max = X.max(axis=0)
        # Уникнення ділення на 0
        self.x_max[self.x_max == self.x_min] += 1

        self.y_min = y.min(axis=0)
        self.y_max = y.max(axis=0)
        self.y_max[self.y_max == self.y_min] += 1

        X_norm = (X - self.x_min) / (self.x_max - self.x_min)
        y_norm = (y - self.y_min) / (self.y_max - self.y_min)

        return X_norm, y_norm

    def _start_training(self):
        if not self.nn: self._create_network()

        raw_data = self._get_data_from_text(self.data_text)
        if len(raw_data) == 0:
            messagebox.showwarning("Увага", "Немає даних для навчання!")
            return

        # Перевірка розмірності
        expected_cols = self.nn.input_size + self.nn.output_size
        if raw_data.shape[1] != expected_cols:
            messagebox.showerror("Помилка", f"Очікується {expected_cols} колонок, отримано {raw_data.shape[1]}")
            return

        try:
            epochs = int(self.ent_epochs.get())
            lr = float(self.ent_lr.get())
            h_act = self.combo_act_hidden.get()
            o_act = self.combo_act_output.get()

            X_norm, y_norm = self._normalize_data(raw_data)

            # Запуск в окремому потоці
            threading.Thread(target=self.nn.train,
                             args=(X_norm, y_norm, epochs, lr, h_act, o_act, self._log)).start()

        except ValueError:
            messagebox.showerror("Помилка", "Перевірте параметри навчання")

    def _copy_train_data(self):
        # Копіюємо дані з вкладки навчання у вкладку перевірки
        data = self.data_text.get("1.0", tk.END)
        self.check_text.delete("1.0", tk.END)
        self.check_text.insert("1.0", data)

    def _calc_check(self):
        if not self.nn: return

        raw_data = self._get_data_from_text(self.check_text)
        if len(raw_data) == 0: return

        X = raw_data[:, :self.nn.input_size]
        y_true = raw_data[:, self.nn.input_size:]

        # Нормалізація входу
        X_norm = (X - self.x_min) / (self.x_max - self.x_min)

        h_act = self.combo_act_hidden.get()
        o_act = self.combo_act_output.get()

        # Прогноз
        y_pred_norm = self.nn.forward(X_norm, h_act, o_act)

        # Денормалізація виходу
        y_pred = y_pred_norm * (self.y_max - self.y_min) + self.y_min

        # Вивід результатів
        self.check_text.delete("1.0", tk.END)
        header = "x1\tx2\td1\ty1\tПомилка\n"
        self.check_text.insert("1.0", header + "-" * 60 + "\n")

        max_err_rel = 0

        for i in range(len(X)):
            x_str = "\t".join([f"{val:.0f}" for val in X[i]])
            d_val = y_true[i][0]
            y_val = y_pred[i][0]
            err = abs(d_val - y_val)

            # Відносна помилка
            if d_val != 0:
                rel = (err / abs(d_val)) * 100
            else:
                rel = 0
            if rel > max_err_rel: max_err_rel = rel

            row = f"{x_str}\t{d_val:.0f}\t{y_val:.4f}\t{err:.4f}\n"
            self.check_text.insert(tk.END, row)

        self.lbl_error.config(text=f"Макс. відн. помилка: {max_err_rel:.2f}%")

    def _calc_predict(self):
        if not self.nn: return

        inp_str = self.ent_predict.get()
        try:
            # Парсинг одного рядка
            parts = inp_str.replace(',', '.').split()
            X = np.array([float(p) for p in parts])

            if len(X) != self.nn.input_size:
                messagebox.showerror("Помилка", f"Треба ввести {self.nn.input_size} чисел")
                return

            # Нормалізація
            X_norm = (X - self.x_min) / (self.x_max - self.x_min)

            h_act = self.combo_act_hidden.get()
            o_act = self.combo_act_output.get()

            y_pred_norm = self.nn.forward(X_norm, h_act, o_act)
            y_pred = y_pred_norm * (self.y_max - self.y_min) + self.y_min

            res_str = f"Вхід: {X} -> Вихід: {y_pred[0]:.4f}\n"
            self.predict_text.insert(tk.END, res_str)

        except ValueError:
            messagebox.showerror("Помилка", "Некоректні дані")


if __name__ == "__main__":
    app = NeurosimulatorApp()
    app.mainloop()