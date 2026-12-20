# Приложение оптимизации размещения и загрузки серверов

## Установка (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск расчёта

```powershell
python -m src.main --input data/example.json --output output
```

## Запуск модульных тестов

```powershell
pytest -v
```

## Формат входного файла JSON

- `servers`: параметры типов серверов `A` и `B` (`cost`, `capacity`, `electricity_cost`);
- `budget`: бюджет закупки $B > 0$;
- `downtime_penalty`: штраф $P > 0$ за единицу необслуженной нагрузки;
- `scenarios`: список объектов `{"name", "demand", "probability"}` ($\sum p_s = 1$);
- `ga_params`: `population_size`, `generations`, `crossover_rate`, `mutation_rate`, `elitism`, `seed`.
