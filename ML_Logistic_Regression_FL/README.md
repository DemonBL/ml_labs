# Практичне завдання 2: Логістична регресія та федеративне навчання

Багатокласова логістична регресія (softmax + крос-ентропія + Ridge, mini-batch GD), реалізована з нуля на `numpy`, та симуляція федеративного навчання (FedAvg) на **Dry Bean Dataset** (7 сортів квасолі).

## Що всередині
- `Lab2_Logistic_Regression_FL.ipynb` — ноутбук з кодом, графіками, висновками та відповідями на теоретичні питання (вже виконаний, з результатами)
- `data/Dry_Bean_Dataset.csv` — розмічена частина Dry Bean (10 834 зерна; Koklu & Ozkan, 2020, UCI / Kaggle, CC BY 4.0)
- `requirements.txt` — версії бібліотек

## Основні результати (Global Test)
| Модель | macro-F1 | log-loss |
|---|---|---|
| Централізована | 0.931 | 0.230 |
| FedAvg, IID (K=5, E=5) | 0.932 | 0.231 |
| FedAvg, Dirichlet α = 1 | 0.931 | 0.236 |
| FedAvg, Dirichlet α = 0.3 | 0.927 | 0.245 |
| FedAvg, Dirichlet α = 0.1 | 0.910 | 0.288 |
| Локальні моделі, α = 0.3 (середнє) | 0.622 | — |

## Запуск
```bash
pip install -r requirements.txt
jupyter notebook Lab2_Logistic_Regression_FL.ipynb
```
Повний прогін займає ~2 хв на CPU. Усі випадкові процеси зафіксовані (`SEED = 42`).
