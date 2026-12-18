# Задача Пуассона, вариант 7

Исходники — `src/`, тесты — `tests/`.
Отчёт — `report/main.tex` (XeLaTeX), результаты расчётов на Polus — `report/results.csv`.

## Сборка и запуск на Polus

Из корня проекта:

```sh
module load OpenMPI/4.0.2
make all build/test_core CXX=g++ MPICXX=mpicxx
mkdir -p results
bsub < scripts/polus.lsf
```

Это запустит тест и расчёты на сетках 20×20, 40×40 и 80×80.
Для больших сеток нужно создать отдельные задания:

```sh
python3 scripts/prepare_jobs.py --suite appendix
bsub < results/jobs/seq-400x600-p1-t1.lsf
```

Остальные задания отправляются так же. Список конфигураций — `scripts/cases.csv`.
Результаты сохраняются в `results/`, состояние очереди показывает `bjobs`.

## MPI + CUDA

На Polus после загрузки OpenMPI и сборки CPU-версий выполните
`make gpu ARCH=sm_60 HOST_COMP=mpicc`. Для другой архитектуры используйте
`make -B gpu ARCH=sm_35 HOST_COMP=mpicc`.

`bsub < scripts/gpu.lsf` сравнивает решения на одном и двух GPU
с последовательной программой. Для сравнения времени всех версий
на одном узле выполните `bsub < scripts/compare.lsf`.
Размер сетки задают переменные M и N, по умолчанию 1000 и 1500.
