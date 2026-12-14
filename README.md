# Лабораторная работа № 8

## Параллелизация явной схемы для одномерного уравнения теплопроводности

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Явная схема для задачи (8.1) лекции 8: последовательная версия, параллельная с `Scatterv`/`Gatherv` на каждом шаге
и параллельная на топологии `Create_cart` с обменом граничными значениями через `Sendrecv`. Оптимизации:
векторизованный шаг, хранение только текущих слоёв, неблокирующий обмен с перекрытием. Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab8/`. Параметры по умолчанию — из лекции: $N = 800$, $M = 300\,000$, $T = 6$.

```bash
python src/explicit_seq.py --kernel numpy            # часть 1, около 9 с
python scripts/plot.py                               # report/solution.png и report/animation.gif
mpiexec -n 4 python src/explicit_scatter.py          # часть 2: Scatterv/Gatherv на каждом шаге
mpiexec -n 4 python src/explicit_cart.py             # часть 3: Create_cart + Sendrecv
mpiexec -n 4 python src/explicit_cart.py --overlap   # часть 3 с неблокирующим обменом
```

Общие параметры всех трёх программ:

| Параметр | Что задаёт |
|---|---|
| `--N`, `--M`, `--T` | число интервалов по $x$, число шагов по времени, конечный момент |
| `--kernel lecture\|loop\|numpy` | шаг по времени: код лекции (индексация numpy в цикле, около 5 минут на полную задачу), тот же цикл над списками Python (по умолчанию, около 2,5 минуты) или векторизованный |
| `--store full\|frames` | `full` — все $M + 1$ слоёв в памяти, как в лекции (1,9 ГБ); `frames` — только текущие слои и кадры для файла |
| `--frames` | сколько слоёв записать в файл (по умолчанию 100) |
| `--output`, `--no-save` | файл результатов (`results_of_calculations.npz`: `x`, `t`, `u`) или без записи |
| `--json` | одна строка JSON для `benchmark.py` |

Программы печатают общее время, время цикла по времени и время обменов (максимум по процессам).

| Файл | Что внутри |
|---|---|
| `src/heat.py` | задача, три ядра шага, разбиение узлов по процессам, общие аргументы |
| `src/explicit_seq.py` | часть 1 |
| `src/explicit_scatter.py` | часть 2 (первый вариант лекции) |
| `src/explicit_cart.py` | часть 3 (второй вариант лекции) и обмен с перекрытием |

### Проверка

```bash
mpiexec -n 1 python scripts/check.py
mpiexec -n 3 python scripts/check.py
mpiexec -n 16 python scripts/check.py
```

Явная схема не содержит сумм по процессам, поэтому все версии обязаны совпасть с последовательной **побитно**.
`check.py` сравнивает все записанные слои для всех версий, ядер шага и способов хранения.

## Замеры

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 1,5 часа) запускает программы на 1, 2, 4, 8, 16 процессах и пишет сырые результаты в
`report/raw/*.json`; отдельные эксперименты — `lecture`, `numpy`, `size`, `kernels` (описание — в начале файла).
`analyze.py` проверяет, что у всех версий одинаковый результат, и строит графики `report/*.png` и таблицы
`report/*.csv`. Если `mpiexec` нет в `PATH`, путь к нему задаётся переменной `MPIEXEC`, список процессов —
переменной `LAB8_PROCS`.

## Проверки кода

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
```
