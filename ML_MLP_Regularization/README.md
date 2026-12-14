# Лабораторна робота № 5–6: нейронна мережа з нуля і регуляризація

Хоптій Дмитро, ФЕІ-42.

MLP `784 → 256 → 128 → 64 → 10` (ReLU, softmax, cross-entropy, mini-batch SGD, He init) повністю на NumPy: прямий прохід, backpropagation, перевірка градієнтів чисельним диференціюванням, збереження/відновлення ваг. Дослідження L1, L2, Dropout, weight clipping, gradient clipping та L2 + Dropout на FashionMNIST: мертві нейрони, sparsity, розподіли ваг, якість.

## Файли
- `Lab5_6_MLP_Regularization.ipynb` — звіт-ноутбук (виконаний; повний прогін ~16 хв на CPU)
- `models/baseline_mlp.npz` — базова модель, `models/best_mlp.npz` — найкраща (Dropout 0.3); формат: `W_i`, `b_i`, `config` (JSON)
- `requirements.txt`
- `data/` — FashionMNIST завантажується ноутбуком автоматично з https://github.com/zalandoresearch/fashion-mnist (у репозиторій не додається, див. `.gitignore`)

## Головні результати (val accuracy, середнє за епохи 26–30)
| Метод | Dead, % | Sparsity, % | Val acc |
|---|---|---|---|
| Без регуляризації | 0.0 | 13.4 | 0.865 |
| L2 λ2=1e-4 / 1e-3 / 1e-2 | 0 / 0 / 4.2 | 14.0 / 20.2 / 76.7 | 0.869 / 0.867 / 0.821 |
| L1 λ1=1e-5 / 1e-4 / 1e-3 | 0 / 0 / 26.8 | 18.5 / 62.2 / 99.1 | 0.867 / 0.862 / 0.800 |
| Dropout 0.1 / 0.3 / 0.5 | 0 / 0 / 0.2 | ≈13.5 | 0.868 / **0.873** / 0.865 |
| Weight clip ±1 / ±0.1 / ±0.05 | 0 / 0.2 / 2.7 | ≈13.5 | 0.865 / 0.855 / 0.763 |
| Grad clip c=5 / 2 / 0.5 | 0 / 0 / 0.9 | ≈13.5–14.2 | 0.862 / 0.870 / 0.864 |
| L2 1e-3 + Dropout 0.2 | 0.2 | 20.5 | 0.865 |
