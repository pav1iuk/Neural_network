import numpy as np
import random
import os
from PIL import Image

def process_image(image_path, target_size=(8, 8)):
    try:
        with Image.open(image_path) as img:
            # 1. Конвертація у відтінки сірого
            img = img.convert('L')
            # 2. Зміна розміру до 8x8 (щоб мережа вчилась швидко)
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            # 3. Перетворення в масив чисел
            img_array = np.array(img)
            # 4. Інверсія (якщо малювали чорним по білому -> робимо білим по чорному)
            img_array = 255 - img_array
            # 5. Нормалізація (0..1)
            return (img_array / 255.0).flatten()
    except Exception as e:
        print(f"Помилка відкриття файлу {image_path}: {e}")
        return None


def load_dataset_from_folders(root_folder):
    X_list = []
    y_list = []

    if not os.path.exists(root_folder):
        print(f"⚠️ Папка '{root_folder}' не знайдена.")
        return None, None, None

    # Отримуємо список папок (класів) і сортуємо їх
    classes = sorted([d for d in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, d))])

    if not classes:
        print("⚠️ Папка dataset порожня або не містить підпапок з класами.")
        return None, None, None

    print(f"Знайдено класи: {classes}")

    for label_idx, class_name in enumerate(classes):
        class_folder = os.path.join(root_folder, class_name)
        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            if img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                features = process_image(img_path)
                if features is not None:
                    X_list.append(features)
                    # One-Hot Encoding (напр. для класу 1 з 3: [0, 1, 0])
                    y_vec = np.zeros(len(classes))
                    y_vec[label_idx] = 1
                    y_list.append(y_vec)

    return np.array(X_list), np.array(y_list), classes

class NeuralNetworkImage:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        # Ваги ініціалізуємо пізніше (через ГА або випадково)
        self.W1 = None
        self.W2 = None

    def set_weights_from_chromosome(self, chromosome):
        """Встановлює ваги з 'генетичного коду'"""
        w1_end = (self.input_size + 1) * self.hidden_size
        w1_flat = chromosome[:w1_end]
        w2_flat = chromosome[w1_end:]

        self.W1 = np.array(w1_flat).reshape((self.input_size + 1, self.hidden_size))
        self.W2 = np.array(w2_flat).reshape((self.hidden_size + 1, self.output_size))

    def _sigmoid(self, x):
        # np.clip запобігає помилкам переповнення
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        """Прямий прохід сигналу"""
        if X.ndim == 1: X = X.reshape(1, -1)

        # Вхід -> Прихований шар (+ bias)
        self.input_layer = np.hstack((np.ones((X.shape[0], 1)), X))
        self.z1 = np.dot(self.input_layer, self.W1)
        self.a1 = self._sigmoid(self.z1)

        # Прихований -> Вихідний шар (+ bias)
        self.hidden_layer = np.hstack((np.ones((self.a1.shape[0], 1)), self.a1))
        self.z2 = np.dot(self.hidden_layer, self.W2)
        self.a2 = self._sigmoid(self.z2)
        return self.a2

    def train_backprop(self, X, y, epochs, learning_rate):
        """Навчання методом зворотного поширення помилки"""
        for epoch in range(epochs):
            # 1. Прямий хід
            output = self.forward(X)

            # 2. Обчислення помилок
            error = y - output
            d_output = error * self._sigmoid_derivative(output)

            error_hidden = d_output.dot(self.W2[1:, :].T)
            d_hidden = error_hidden * self._sigmoid_derivative(self.a1)

            # 3. Оновлення ваг
            self.W2 += self.hidden_layer.T.dot(d_output) * learning_rate
            self.W1 += self.input_layer.T.dot(d_hidden) * learning_rate

            if epoch % 100 == 0:
                loss = np.mean(np.square(error))
                print(f"   [Backprop] Епоха {epoch}: Помилка MSE = {loss:.5f}")

    def evaluate(self, X, y):
        """Перевірка точності у відсотках"""
        if len(X) == 0: return 0.0
        predictions = self.forward(X)
        pred_labels = np.argmax(predictions, axis=1)
        true_labels = np.argmax(y, axis=1)
        return np.mean(pred_labels == true_labels)

class GeneticOptimizer:
    def __init__(self, nn_structure, pop_size, mutation_rate):
        self.structure = nn_structure
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        # Розрахунок загальної кількості ваг (довжина хромосоми)
        self.chrom_len = ((nn_structure[0] + 1) * nn_structure[1]) + \
                         ((nn_structure[1] + 1) * nn_structure[2])
        self.population = []
        self._init_population()

    def _init_population(self):
        for _ in range(self.pop_size):
            # Випадкові ваги від -1 до 1
            chrom = np.random.uniform(-1, 1, self.chrom_len)
            self.population.append(chrom)

    def fitness(self, chromosome, X, y, nn_instance):
        """Пристосованість = Точність розпізнавання"""
        nn_instance.set_weights_from_chromosome(chromosome)
        return nn_instance.evaluate(X, y)

    def evolve(self, X, y, generations, nn_template):
        print(f"\n--- Старт Генетичного Алгоритму ---")
        for gen in range(generations):
            # Оцінка кожного індивіда
            scores = [self.fitness(ind, X, y, nn_template) for ind in self.population]
            best_score = max(scores)
            print(f"   [ГА] Покоління {gen + 1}/{generations}: Найкраща точність = {best_score:.4f}")

            # Якщо точність достатня - виходимо
            if best_score > 0.98: break

            # Селекція (беремо топ 50%)
            sorted_pop = [x for _, x in sorted(zip(scores, self.population), key=lambda p: p[0], reverse=True)]
            survivors = sorted_pop[:self.pop_size // 2]

            new_pop = survivors[:]

            # Схрещування та мутація
            while len(new_pop) < self.pop_size:
                parent1 = random.choice(survivors)
                parent2 = random.choice(survivors)
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                new_pop.append(child)

            self.population = new_pop

        # Повертаємо найкращого
        final_scores = [self.fitness(ind, X, y, nn_template) for ind in self.population]
        return self.population[np.argmax(final_scores)]

    def _crossover(self, p1, p2):
        point = random.randint(1, self.chrom_len - 1)
        return np.concatenate((p1[:point], p2[point:]))

    def _mutate(self, chrom):
        for i in range(len(chrom)):
            if random.random() < self.mutation_rate:
                chrom[i] += np.random.normal(0, 0.1)  # Невеликий зсув ваги
        return chrom


def recognize_single_image(nn_instance, image_path, class_names):
    print(f"\n>>> Розпізнавання файлу: {image_path}")

    if not os.path.exists(image_path):
        print("❌ Файл не знайдено.")
        return

    features = process_image(image_path)
    if features is None: return

    # Прогноз
    output = nn_instance.forward(features)
    predicted_idx = np.argmax(output)
    confidence = output[0][predicted_idx]

    print(f"   Результати виходів нейронів: {output[0].round(2)}")
    print(f"✅ ВІДПОВІДЬ: Клас '{class_names[predicted_idx]}' (Впевненість: {confidence:.1%})")


# ГОЛОВНИЙ БЛОК ЗАПУСКУ
if __name__ == "__main__":
    DATASET_DIR = "dataset"
    TEST_IMAGE = "test_image.png"  # Змініть на назву вашого файлу для тесту

    # 1. Завантаження даних
    print("1. Завантаження набору даних...")
    X, y, classes = load_dataset_from_folders(DATASET_DIR)

    if X is None:
        print("\nУВАГА! Датасет не знайдено.")
        print("Створюю випадкові дані для демонстрації роботи коду...")
        X = np.random.rand(100, 64)
        y = np.eye(2)[np.random.randint(0, 2, 100)]  # 2 класи
        classes = ["Class_0", "Class_1"]

    print(f"   Завантажено {len(X)} зображень. Класи: {classes}")

    # Налаштування мережі
    INPUT_NODES = 64  # 8x8 пікселів
    HIDDEN_NODES = 32
    OUTPUT_NODES = len(classes)

    nn = NeuralNetworkImage(INPUT_NODES, HIDDEN_NODES, OUTPUT_NODES)

    # 2. Генетичний алгоритм (Пошук стартових ваг)
    ga = GeneticOptimizer((INPUT_NODES, HIDDEN_NODES, OUTPUT_NODES), pop_size=20, mutation_rate=0.05)
    best_weights = ga.evolve(X, y, generations=15, nn_template=nn)

    nn.set_weights_from_chromosome(best_weights)
    print(f"\nТочність після Генетики: {nn.evaluate(X, y):.2%}")

    # 3. Backpropagation (Дошліфовка)
    print("\n3. Старт Backpropagation...")
    nn.train_backprop(X, y, epochs=1500, learning_rate=0.05)
    print(f"Фінальна точність: {nn.evaluate(X, y):.2%}")

    # 4. Тест на зображенні
    recognize_single_image(nn, TEST_IMAGE, classes)