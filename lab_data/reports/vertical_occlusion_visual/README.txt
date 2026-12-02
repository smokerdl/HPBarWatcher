Визуальный отчёт по вертикальному перекрытию HPBarWatcher

Три примера: исходные тестовые PNG 131438, 132457, 165602. На каждый нанесена маска 1x5 px цветом RGB (43, 28, 21).
Результат во всех случаях: детектор принимает кадр, но HP меняется с 82/82 до 81/82. ES и Mana сохраняются.
Контроль: на кадре 131438 маска той же площади расположена горизонтально (5x1); детектор её отбраковывает.
SVG report embeds original and modified screenshot crops. Standalone PNGs are altered crops. results.json records detector output.
Исходные файлы и production-код не изменялись.