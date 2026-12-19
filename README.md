# Задача Дирихле для уравнения Пуассона · вариант 7

[Отчёт](report/Rachkov_617_MPI_CUDA.pdf) · [Замеры CPU](report/results.csv) · [Сравнение CPU и GPU](report/profile.csv)

## Сборка на Polus

```sh
module load OpenMPI/4.0.2
make all build/test_core CXX=g++ MPICXX=mpicxx
make gpu ARCH=sm_60 HOST_COMP=mpicc
```

## Запуск

```sh
bsub < scripts/gpu.lsf
bsub < scripts/compare.lsf
M=800 N=1200 bsub < scripts/compare.lsf
M=1200 N=1800 bsub < scripts/compare.lsf
M=12000 N=18000 STEPS=20 bsub < scripts/compare.lsf
M=16000 N=24000 STEPS=20 PAIR_ONLY=1 bsub < scripts/compare.lsf
```

`gpu.lsf` сверяет решения на сетке 80×80. `compare.lsf` запускает шесть конфигураций на сетке 1000×1500 по умолчанию. `PAIR_ONLY=1` оставляет только два GPU.

Сводка по шести запускам — `python3 scripts/compare.py compare-<номер задания>`. Для теста на 20 шагов добавьте `--steps 20`. Этот тест измеряет время без требования сходимости.

Для первой части работы используйте `mkdir -p results` и `bsub < scripts/polus.lsf`. Задания для больших сеток создаёт `python3 scripts/prepare_jobs.py --suite appendix`.
