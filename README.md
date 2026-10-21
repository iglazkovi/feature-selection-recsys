# Отбор признаков для рекомендательных систем

Пусть $A\in\mathbb{R}^{M\times N}$ - матрица взаимодействий пользователей
с объектами, а $F\in\mathbb{R}^{N\times K}$ - матрица признаков объектов.
У нового объекта взаимодействий ещё нет, поэтому его аудиторию приходится
предсказывать по контенту. Мы хотим выбрать $s$ признаков, достаточных
для такого предсказания.

## Команда

Илья Глазков, Артем Мингазов

## Данные

Предварительно планируем использовать какие-то из следующих датасетов:

1. [EB-NeRD](https://recsys.eb.dk/dataset/)
2. [MIND](https://msnews.github.io/)
3. [Goodreads](https://mengtingwan.github.io/data/goodreads.html), раздел crime
4. [H&M](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
5. [KION](https://github.com/irsafilo/KION_DATASET)
6. [Amazon Video Games](https://amazon-reviews-2023.github.io/)
7. [Steam](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#steam)
8. [BeerAdvocate](https://mcauleylab.ucsd.edu/public_datasets/data/datasets.html#beer)


## План работы

1. Подготовить сетап экспериментов, изучить, какие из датасетов наиболее подходят для сравнения.
2. Воспроизвести существующие методы отбора признаков и сравнить их с использованием всех признаков.
3. Разработать и проверить собственные методы с учётом поведения пользователей и зависимостей между признаками.
4. Сравнить точность предсказания аудитории, число признаков и время работы.