# Источник данных

`opsd_germany_daily.csv` — снимок [файла из репозитория Jen Fly](https://github.com/jenfly/opsd/blob/master/opsd_germany_daily.csv). Первичные данные собраны проектом [Open Power System Data, выпуск 2018-06-30](https://data.open-power-system-data.org/time_series/2018-06-30/). Суточные значения потребления (`Consumption`) представлены в ГВт·ч. Источник суммирует часовые значения по суткам UTC при наличии всех 24 наблюдений. Агрегация описана в [ноутбуке источника](https://github.com/jenfly/opsd/blob/master/time-series-preprocessing.ipynb).

SHA-256 исходного CSV: `729b025d984497827cb6b89048d7c2c6a551e7aa727bc47ea0b74a2d1e84675d`.

Лицензия репозитория с предварительной обработкой приведена в [LICENSE-jenfly.txt](LICENSE-jenfly.txt). Условия распространения первичных рядов приведены в [описании OPSD](https://data.open-power-system-data.org/time_series/).
