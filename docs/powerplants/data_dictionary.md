# Словарь данных основной выгрузки

Файл: `powerplants_eu.csv` (дата среза 2026-12-11). Кодировка UTF-8, разделитель — запятая, десятичная точка, пропуски — пустые поля.

| Столбец | Содержание |
|---|---|
| `plant_id` | Устойчивый идентификатор станции |
| `name` | Каноническое название |
| `country` | ISO alpha-2 |
| `region` | Административный регион |
| `latitude` | Широта, WGS84 |
| `longitude` | Долгота, WGS84 |
| `location_accuracy` | exact/approximate/area_only/unknown |
| `location_method` | Метод определения координат |
| `capacity_mw` | Подтверждённая мощность действующей части, МВт |
| `capacity_basis` | Базис мощности |
| `capacity_completeness` | complete/partial/unknown |
| `capacity_lower_bound_mw` | Нижняя оценка по блокам, МВт |
| `capacity_reference_date` | Дата актуальности мощности |
| `fuel_type` | Класс топлива |
| `technology` | Технология |
| `is_storage` | Признак накопления |
| `status` | Статус эксплуатации |
| `status_reference_date` | Дата сведений о статусе |
| `status_confidence` | Класс достоверности статуса |
| `commissioning_year` | Год ввода |
| `unit_count` | Число идентифицированных блоков |
| `generation_mwh` | Фактическая выработка, МВт·ч |
| `generation_year` | Год выработки |
| `generation_basis` | gross/net/unknown |
| `generation_gwh` | Производное: МВт·ч/1000 |
| `source` | Идентификаторы источников |
| `source_count` | Число независимых семейств источников |
| `verification_date` | Дата проверки записи |
| `quality_flags` | Коды ограничений |

## Дополнительные файлы

| Файл | Содержание |
|---|---|
| `powerplants_eu_complete.csv` | подвыборка с валидными координатами, подтверждённым статусом и полной мощностью |
| `powerplants_unverified.csv` | статус не подтверждён (unknown/standby/временно остановлена) |
| `powerplants_excluded.csv` | строящиеся, планируемые, закрытые, отменённые |
| `powerplants_storage.csv` | чистые накопители (не генерация) |
| `powerplants_non_eu.csv` | объекты вне ЕС-27 |
| `powerplant_units.csv` | генерирующие блоки с привязкой к станции |
| `powerplant_generation.csv` | фактическая выработка по станциям и периодам |
| `plant_technology_capacity.csv` | мощность по технологиям внутри смешанных объектов |