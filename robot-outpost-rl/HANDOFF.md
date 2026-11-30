# Финальный запуск на своей машине (RTX 4070 Ti 12 ГБ) — пошагово

## 0. Что скачать с Google Drive (пока доступно)
Папка `robot_outpost/` целиком, минимум:
- `runs/baseline/s1..s3/training.csv` (нужны для графика сравнения);
- `runs/a2_dev/` и `runs/rainbow_dev/` (результаты подбора, для отчёта);
- картинки `dev_all_vs_baseline.png`, `baseline_seeds123.png`.

## 1. Окружение (один раз)
Python 3.10–3.13. Создайте виртуальное окружение и поставьте:
```
pip install gymnasium==1.1.1 Pillow matplotlib tyro
```
PyTorch с CUDA: команду выберите на https://pytorch.org/get-started/locally/ (Stable → ваша ОС → pip → CUDA).
Проверка: `python -c "import torch; print(torch.cuda.is_available())"` должно вывести `True`.

## 2. Репозиторий
1. Сделайте форк https://github.com/ZoyaV/robot-outpost-rl на GitHub.
2. `git clone <ссылка на ВАШ форк>` и перейдите в папку.
3. Распакуйте `stage3_overlay.zip` В КОРЕНЬ репозитория (с заменой файлов): появятся `agent/`, `train_rainbow.py`, `train_masked.py`, `run_final.py`, `validate_agent.py`, `plot_compare.py`.
4. Положите CSV бейзлайна: `runs/baseline/s1/training.csv`, `s2`, `s3`.
   (Если их нет: `python train.py --seed 1 --output runs/baseline/s1`, то же для 2 и 3.)

## 3. Проверки перед запуском (30 секунд)
```
python -m agent.check_parser 50     # coins/t/plants/mask/zhp/bar = 0 ошибок (zcount: единицы процентов допустимы)
python -m agent.check_dqn           # n-step mismatches: 0
python -m agent.check_rainbow       # mismatching entries: 0
```
Если хоть что-то из первых трёх «0 ошибок» нарушено — не запускайте, пришлите вывод.

## 4. Финальный запуск (одна команда)
```
python run_final.py
```
Что она делает сама: определяет по свободной видеопамяти, сколько сидов запускать параллельно (на 12 ГБ — 2, потом третий);
обучает Rainbow на сидах 1, 2, 3 по 100 000 шагов — **по одному запуску на сид**; проверяет чекпоинты на 500 эпизодах
(сиды 200000–200499); строит `comparison_seeds123.png` и пишет `runs/rainbow_final/metrics.txt`.

Следите за строками лога (`runs/rainbow_final/log_s1.txt`): `SPS=` — скорость (шагов/с), время ≈ 100000 / SPS секунд;
`skipped=` — должно быть 0 (если растёт — сеть расходится, пришлите лог).
Если прервалось: просто запустите ту же команду — завершённые сиды пропускаются, прерванный пойдёт заново.
`CUDA out of memory`: `python run_final.py --parallel 1`.

## 5. Что получится
- `comparison_seeds123.png` — график сидов 1–3: среднее ± разброс, кривая бейзлайна на тех же сидах (это то, что нужно сдать);
- `runs/rainbow_final/metrics.txt` — пик усреднённой кривой, среднее по точкам, число точек выше порога бейзлайна;
- `runs/rainbow_final/validation_500eps.txt` — оценка финального (`checkpoint.pt`) и лучшего (`best.pt`) чекпоинта на 500 эпизодах.
  Для сдачи ориентируйтесь на `checkpoint.pt`; `best.pt` выбран по тем же 50 эпизодам, что и график, поэтому оптимистичен.

## 6. Правила честности (важно для отчёта)
- Финал — ОДИН запуск на сид. Не перезапускать «до лучшего» и не менять гиперпараметры после просмотра результатов на сидах 1–3.
- Подбор делался на dev-сидах 11–13 (A2 против Rainbow): это указывается в README.
- Если финальный результат хуже dev-результата — это нормально (разброс между сидами ±5–10), так и пишем.

## 7. Сдача
```
git add agent train_rainbow.py train_masked.py run_final.py validate_agent.py plot_compare.py comparison_seeds123.png README.md
git commit -m "Rainbow + CV action mask"
git push
```
`runs/` с чекпоинтами в git не добавляйте (большие файлы); CSV кривых (`runs/*/s*/training.csv`) добавить можно.

## 8. Шаблон README (подставьте числа из metrics.txt и validation_500eps.txt)
```
# Recovery Battle — Rainbow + CV action mask

## Что изменено
- База: CleanRL `rainbow_atari.py` (MIT, LICENSE-CleanRL) → `train_rainbow.py`: NoisyNets, Dueling, C51, PER, n-step (n=5), Double DQN.
- `agent/frame_parser.py`: разбор RGB-кадра средствами CV (шаблоны из ассетов игры): монеты, ход, растения в клетках →
  маска легальных действий и 4 скалярных признака. Используется только пиксельный кадр; состояние симулятора не читается.
  Маска применяется при выборе действия и в Double-Q цели.
- Буфер: каждый кадр хранится один раз; n-step окно сбрасывается в конце эпизода (в оригинале последние переходы терялись).
- 2 градиентных шага на шаг среды; reward_scale 0.1, C51 на [0, 7]; защита от нечисловых потерь/приоритетов.
- Оценка как в бейзлайне: каждые 10k шагов, 50 эпизодов, сиды 100000–100049.

## Сиды
Подбор (A2 против Rainbow): 11, 12, 13. Финальный запуск: 1, 2, 3, по одному запуску на сид, 100 000 шагов.

## Результаты (сиды 1, 2, 3)
- Бейзлайн Nature CNN: пик усреднённой кривой = ...
- Rainbow + маска: пик усреднённой кривой = ..., точек выше порога: ../10
- 500 эпизодов (сиды 200000–200499), финальный чекпоинт: ... / ... / ...
![curves](comparison_seeds123.png)
```
