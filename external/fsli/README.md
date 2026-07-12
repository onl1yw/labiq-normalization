# ФСЛИ

Скачайте актуальную выгрузку «Федеральный справочник лабораторных исследований» с
официального портала НСИ Минздрава России: <https://nsi.rosminzdrav.ru/>.

Распакуйте CSV и сохраните его как `external/fsli/fsli.csv`. Этот файл игнорируется Git.
Приложение ожидает UTF-8 CSV с разделителем `;` и колонками:

```text
ID;LOINC;FULLNAME;ENGLISHNAME;SHORTNAME;SYNONYMS;ANALYTE;SPECANALYTE;
MEASUREMENT;UNIT;SPECIMEN;TIMECHAR;METHODTYPE;SCALETYPE;TESTSTATUS;GROUP;NMU
```

По умолчанию индексируются только строки со значением `Актуальный` в `TESTSTATUS`.
Репозиторий не перераспространяет сам справочник; версия данных остается явной частью
конфигурации конкретного развертывания.
