import numpy as np
from surprise import Dataset
from surprise.model_selection import train_test_split

# Загрузка данных
data = Dataset.load_builtin('ml-100k', prompt=False)
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

n_users = trainset.n_users
n_items = trainset.n_items

# Собираем наблюдения: (внутренние id, рейтинг)
observations = [(u, i, r) for u in range(n_users) for (i, r) in trainset.ur[u]]

print(f"Пользователей: {n_users}, Фильмов: {n_items}")
print(f"Наблюдаемых рейтингов в train: {len(observations)}")

# Гиперпараметры
k = 20                # ранг факторизации
lambda_reg = 0.01     # коэффициент L2 (соответствует λ в ядерной норме)
alpha = 0.01          # шаг SGD
n_epochs = 30

np.random.seed(42)
U = np.random.normal(scale=1.0 / np.sqrt(k), size=(n_users, k))  # user factors
V = np.random.normal(scale=1.0 / np.sqrt(k), size=(n_items, k))  # item factors

# Обучение
for epoch in range(n_epochs):
    np.random.shuffle(observations)
    sq_err = 0.0

    for u, i, r_true in observations:
        pred = np.dot(U[u], V[i])
        err = pred - r_true  # обратите внимание: pred - true

        # Градиенты от (1/2)*(pred - r)^2 + (λ/2)*(||u||^2 + ||v||^2)
        grad_u = err * V[i] + lambda_reg * U[u]
        grad_v = err * U[u] + lambda_reg * V[i]

        # SGD-обновления
        U[u] -= alpha * grad_u
        V[i] -= alpha * grad_v

        sq_err += err ** 2

    train_rmse = np.sqrt(sq_err / len(observations))
    if epoch % 5 == 0:
        print(f"Epoch {epoch:2d}, Train RMSE: {train_rmse:.4f}")

# Тестирование
test_errors = []
for (raw_u, raw_i, r_true) in testset:
    try:
        u_inner = trainset.to_inner_uid(raw_u)
        i_inner = trainset.to_inner_iid(raw_i)
        pred = np.dot(U[u_inner], V[i_inner])
    except ValueError:
        # Cold-start: используем глобальное среднее
        pred = trainset.global_mean
    test_errors.append(r_true - pred)

test_rmse = np.sqrt(np.mean(np.square(test_errors)))
print(f"\nTest RMSE: {test_rmse:.4f}")