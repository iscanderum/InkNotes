# Рукописные нотные коллекции в открытом доступе

Проверено 29 ноября 2026 (America/Toronto). Каталог для обучения и оценки InkNotes: только публично скачиваемые или собираемые по API/IIIF рукописные партитуры.

Уже разобранные в `docs/DATA_SOURCES.md` наборы здесь только кратко упомянуты, без повторного полного описания. Сканы филармонии сюда не входят. Пересечения между библиотеками велики: один и тот же автограф часто лежит и в IMSLP, и в локальном IIIF, и в записи RISM.

Проверка URL: HTTP 200 с этой машины, если не указано иное. Gallica с этой сети отвечает 403 (Cloudflare), как уже отмечено в `docs/DATA_SOURCES.md`; страницы при этом существуют. Сайт Bach Digital 29.11.2026 не открывался (таймаут). РНБ, РГБ и НЭБ с этой сети не открылись или дали 403. MDZ (BSB) показывает защиту Anubis; корневые страницы коллекций отвечают 200.

Сканы в git не кладутся. Загрузка группы с расшифровкой: `python manuscripts_fetch.py`. Проба Берлина и Дрездена: `python manuscripts_iiif.py`.

---

## A. Рукописи с эталонной расшифровкой

(MEI, MusicXML, `**kern`, ABC/LilyPond или символьная разметка.) Отсортировано по ценности для InkNotes: сначала полные страницы обычной западной нотации с MusicXML/`**kern`, затем символьная разметка, затем невмы/мензура и изолированные знаки.

### Уже есть в docs/DATA_SOURCES.md

1. **MusiCorpus v1.0** — высший приоритет этапа 4. 1309 исторических/в основном рукописных страниц, MusicXML + COCO-символы (у 100 страниц ещё MuNG). 14,1 ГиБ, CC BY-NC-SA 4.0. LINDAT: <https://lindat.mff.cuni.cz/repository/handle/20.500.12800/1-6147> (проверено, 200).

2. **Debussy OMR** — 101 полная страница автографов + 491 вырезанная система, JPEG + MusicXML 4.0. ~246 МБ и ~339 МБ, CC BY 4.0. HF: <https://huggingface.co/datasets/HugoSchtr/debussy-omr-fullpage-lvl>, <https://huggingface.co/datasets/HugoSchtr/debussy-omr-system-lvl> (оба 200). Исходники с Gallica: для ИИ у BnF отдельные правила.

3. **JAZZMUS** — 293 рукописные джазовые страницы (163 пьесы, 2021 стан), MusicXML + `**kern` + bbox станов. ~137 МБ, CC BY-NC 4.0, доступ на HF по заявке. <https://huggingface.co/datasets/PRAIG/JAZZMUS> (200). Не оркестр.

4. **Digital Polish Scores** — 117 полных страниц, изображение + транскрипция. 113 МБ, некоммерческое использование, заявка на HF. <https://huggingface.co/datasets/PRAIG/polish-scores> (200).

5. **MUSCIMA++ v2.0 + CVC-MUSCIMA** — 140 размеченных страниц (91 255 знаков, MuNG) из 1000 рукописных листов 50 почерков. Символьная разметка и граф, не MusicXML партитуры. CC BY-NC-SA 4.0. См. основной список.

6. **Capitan / BimodalHandwrittenSymbols** — 10 230 рукописных мензуральных знаков, 30 классов (не полные страницы). 13,9 МБ. Зеркало: <https://github.com/apacha/OMR-Datasets/releases/download/datasets/BimodalHandwrittenSymbols.zip> (200, 14 535 718 байт). Полные страницы Capitan (~96–100 л. из собора Эль-Пилар, Сарагоса, с транскрипцией станов) публично не выложены, только по запросу авторам (`malfaro@dlsi.ua.es`).

### Новые наборы с разметкой (не было в основном списке)

7. **Baró Single Stave Dataset (BaroMuscima)** — 95 рукописных однострочных партитур из MUSCIMA, размеченных на уровне символов / упрощённой последовательности (end-to-end). Это подмножество CVC-MUSCIMA, не новый почерк, но другая форма GT.
   - URL: официальная страница <http://pages.cvc.uab.es/abaro/datasets.html>. Зеркало: <https://github.com/apacha/OMR-Datasets/releases/download/datasets/BaroMuscima.zip> (200, 1 833 769 байт ≈ 1,75 МБ). Прямой файл со страницы: <http://pages.cvc.uab.es/abaro/datasets/MUSCIMA_ABARO.zip>.
   - Формат: изображения + упрощённая кодировка / символьная разметка.
   - Лицензия: как у MUSCIMA (CC BY-NC-SA 4.0), цитировать Baró et al., PRL 2019.
   - Загрузка: прямой zip.

8. **music-ocr-vectors** — 239 современных рукописных (нарисованных от руки) партитур, не исторические автографы. Полезно как дополнительный почерк, но домен другой.
   - URL: <https://huggingface.co/datasets/Dddixyy/music-ocr-vectors> (200).
   - Объём: 239 образцов.
   - Формат: изображение + SVG + ABC + LilyPond.
   - Лицензия: по карточке — свободно для исследований, личного и коммерческого использования (проверить карточку перед коммерцией).
   - Загрузка: `datasets.load_dataset("Dddixyy/music-ocr-vectors")`.

9. **HOMUS и HOMUS 2.0** — изолированные рукописные знаки (онлайн-траектории + офлайн-картинки), не страницы.
   - URL: официально <https://grfia.dlsi.ua.es/homus/> (200). Зеркала: <https://github.com/apacha/OMR-Datasets/releases/download/datasets/HOMUS.zip> (200, 4,34 МБ), <https://github.com/apacha/OMR-Datasets/releases/download/datasets/HOMUS-2.0.zip> (200, 5,00 МБ).
   - Объём: около 15 200 знаков, 32 класса.
   - Формат: текстовые траектории штрихов; из них рендерятся изображения.
   - Лицензия: для исследований, цитировать Calvo-Zaragoza & Oncina, ICPR 2014.
   - Загрузка: прямой zip.

10. **Fornés Music Symbols** — 4100 рукописных изолированных знаков, 7 классов (ключи и альтерации).
    - URL: <https://github.com/apacha/OMR-Datasets/releases/download/datasets/Music_Symbols.zip> (200, 3,17 МБ). Каталог: <https://apacha.github.io/OMR-Datasets/> (200).
    - Формат: чёрно-белые изображения знаков.
    - Лицензия: для исследований, цитировать работы Fornés et al.
    - Загрузка: прямой zip.

11. **Measuring Polyphony** — средневековые мотеты (мензура / чёрная нотация), не CWMN филармонии, но это редкий случай «факсимиле + кодировка».
    - URL: <https://measuringpolyphony.org/> (200), файлы: <https://github.com/MeasuringPolyphony/mp-music-files> (200).
    - Объём: 61 трёх- и четырёхголосый мотет (Montpellier, Fauvel, Brussels Rotulus, Ivrea); в сопутствующем репозитории упоминаются порядка 128 MEI-файлов.
    - Формат: MEI (современная и мензуральная запись) на сайте проекта; в git-репозитории сейчас MusicXML и Sibelius. Изображения рукописей по ссылкам на библиотеки.
    - Лицензия: CC BY 3.0, атрибуция проекту.
    - Загрузка: `git clone` репозитория; картинки — через IIIF держателей.

12. **Cantus Ultimus / CantusCorpus (SIMSSA)** — григорианские невмы, не обычная нотация XIX–XX вв. Ценно для самообучения на «грязных» пергаментах и как отдельная постановка, не как прямой train для филармонии.
    - URL рукописей и IIIF: <https://cantus.simssa.ca/manuscripts/> (200), манифесты: <https://cantus.simssa.ca/manifests/>. Каталог распевов: <https://cantus.uwaterloo.ca/> (200). Корпус текстов/мелодий: <https://github.com/dact-chant/CantusCorpus> (200). Релиз с текстами: <https://github.com/dact-chant/CantusCorpus/releases/download/v1.0/chants.csv>.
    - Объём: на портале Ultimus — порядка 13 оцифрованных источников, у отдельных книг 180–903 фолио (грубо тысячи листов, не десятки тысяч). `chants.csv` релиза v1.0 — около 247 МБ.
    - Формат: JPEG/TIFF через IIIF + MEI по фолиантам; CantusCorpus — тексты/вольпиано, CC BY-NC-SA 4.0.
    - Загрузка: IIIF-манифесты по списку; тексты — файл релиза, не только git (в git лежат скрипты сборки).

13. **Beethovens Werkstatt** — научная кодировка вариантов автографов Бетховена (MEI) с привязкой к факсимиле. Мало страниц, зато эталон высокого качества. Не замена большого корпуса.
    - URL данных: <https://github.com/beethovenswerkstatt/data> (200). Факсимиле: <https://beethovens-werkstatt.de/facs/> (200).
    - Формат: MEI по модулям проекта; изображения на сайте / через библиотеки-держатели.
    - Лицензия: смотреть NOTICE/LICENSE репозитория; факсимиле — права держателей (часто Beethoven-Haus: просмотр можно, массовая перепубликация и коммерция только с разрешения).
    - Загрузка: git-репозиторий MEI; картинки не выкладывать в открытый репозиторий без проверки прав.

14. **Old Music Scores by Pau Llinàs (Baró et al., ICFHR 2020)** — 245 вырезанных тактов с XVIII-векового мотета, разметка для seq2seq.
    - URL: та же страница Baró, <http://pages.cvc.uab.es/abaro/datasets.html>. Прямой архив: <http://pages.cvc.uab.es/abaro/datasets/ABaro_HistoricalScores.zip>.
    - Объём: 245 тактов (147/49/49 train/val/test).
    - Формат: изображения тактов + последовательность.
    - Лицензия: на странице указана CC BY-NC-SA 4.0; цитировать Baró, Badal, Fornés, ICFHR 2020.
    - Загрузка: ссылка «Download here» на странице датасетов Baró.

### Не скачивается свободно (не класть в очередь загрузки)

- **FMT-M / FMT-C** (Fondo de Música Tradicional, IMF-CSIC): в статьях 2025–2026 это 205 и 86 рукописных страниц с транскрипциями. Публично нет, только по запросу (`malfaro@dlsi.ua.es`). Сами сканы архива смотреть в группе B.
- **Полные страницы Capitan** (~96–100): см. выше, только по запросу.
- **Mozarteum (101 страница из статей SMT++)**: публично не выложен, только по запросу авторам. Уже отмечено в основном списке.
- **NMA / Digital Mozart Edition**: массовое скачивание запрещено, для обучения не брать.

---

## B. Крупные коллекции сканов без эталонной расшифровки

Для самообучения, домена и теста. Объёмы — число дел или страниц по заявлениям библиотек / API, не уникальные страницы (пересечения с IMSLP и RISM почти везде). Отсортировано по ценности: объём рукописных партитур CWMN XVII–XX вв., удобство массовой загрузки, ясность лицензии.

1. **SLUB Dresden, «Dresden Court Music» (Hofmusik)** — самый большой цельный массив исторических партитур. Три проекта (Schrank II, Opernarchiv, Hofkirche / Königliche Privat-Musikaliensammlung): около 5600 единиц и **1 121 000 оцифрованных страниц**, в основном рукописи конца XVII — начала XX в. (в Schrank II из ~1750 источников только 11 печатных).
   - URL: <https://hofmusik.slub-dresden.de/en/> (200). Поиск и цифровые копии — через Digital Collections SLUB, плюс RISM-OPAC.
   - Формат: сканы страниц (JPEG/PDF) в цифровых коллекциях.
   - Лицензия: просмотр бесплатный; условия SLUB — свободное личное и научное использование, коммерция по правилам конкретного объекта (общественное достояние vs CC BY-SA 4.0). См. <https://nutzungshinweis.slub-dresden.de/>.
   - Загрузка: OAI-PMH сейчас отвечает с <https://digital.slub-dresden.de/oai/> и перенаправляет на <https://sachsen.digital/oai>. Наборы: `project-dresden-court-music` (около 1796 единиц), `project-dresden-opera-archive`, `project-dresden-court-church-music`, `project-private-royal-music-collection`. Картинки — JPEG в METS (`*.medium.jpg` на `digital.slub-dresden.de`). Не долбить сайт без паузы.

2. **RISM Online (слой обнаружения, не хранилище файлов)** — лучшая точка входа «найти все оцифрованные рукописи с IIIF». Проверено API 29.11.2026:
   - `has-digitization:true` — **256 051** источник;
   - `has-iiif:true` — **89 384** источника;
   - `has-iiif:true` + `source-type:manuscript` — **54 276** рукописей с IIIF-манифестом.
   - URL: <https://rism.online/> (200). API: <https://rism.online/docs/api/api/> (200). Пример: `https://rism.online/search?mode=sources&q=*&fq=has-iiif:true` с заголовком `Accept: application/ld+json` (размер страницы только 20/40/100).
   - Формат: JSON-LD записи + ссылка на IIIF-манифест держателя.
   - Лицензия: метаданные RISM по правилам RISM Digital; права на изображения — у библиотек-держателей, их и соблюдать.
   - Загрузка: обойти Search API, забрать `hasIIIFManifest`, качать изображения с IIIF держателя (не с rism.online). Это агрегатор: те же объекты, что в SBB, Gallica, BSB, LoC и т.д.

3. **IMSLP, категория Manuscripts** — крупнейший публичный каталог сканов рукописей и копий переписчиков (голографы и копии). На 29.11.2026 в категории **27 143 страницы-работы** (это карточки произведений/файлов, не число графических страниц). Значительная часть — PD с IMSLP, часть — ссылки на внешние зум-просмотрщики библиотек.
   - URL: <https://imslp.org/wiki/Category:Manuscripts> (200). Обзор архивов-источников: <https://imslp.org/wiki/IMSLP:Universities_and_Libraries>.
   - Формат: PDF или изображения; иногда только ссылка на Gallica/SBB/LoC.
   - Лицензия: у большинства старых автографов Public Domain (в карточке IMSLP: статус V/V/V или аналог). Новый набор и водяные знаки некоторых порталов — по правилам источника. Не выкладывать пачку сканов в публичный git.
   - Загрузка: официального bulk-API нет. Поштучно PDF с карточки; для внешних архивов — их IIIF (см. <https://imslp.org/wiki/IMSLP:Obtaining_High-Resolution_Images>). Соблюдать ToS IMSLP и не парсить агрессивно. Конкретные автографы для этапа 5 уже перечислены в основном списке (Бах, Бетховен, Брамс, Моцарт, Гайдн) — здесь не дублируются.

4. **Staatsbibliothek zu Berlin, Digitalisierte Sammlungen (музыка)** — один из лучших прямых IIIF-корпусов оркестровых автографов (Бах, Бетховен и др.). По OAI 29.11.2026: набор `musik` — **49 664** объекта; `musiknoten` — **16 823**; `musikdrucke` — **9149**. Разница `musiknoten` − `musikdrucke` ≈ **7674**, близко к публично называемым **7573 цифровым музыкальным рукописям**.
   - URL: <https://digital.staatsbibliothek-berlin.de/> (200). Обзор оцифровки отдела музыки: <https://staatsbibliothek-berlin.de/die-staatsbibliothek/abteilungen/musik/recherche-und-ressourcen/digitalisate> (200). Документация API: <https://lab.sbb.berlin/dc/?lang=en> (200).
   - Формат: JPEG через IIIF 2.x. Манифест: `https://content.staatsbibliothek-berlin.de/dc/{PPN}/manifest`. Картинка полного кадра: `https://content.staatsbibliothek-berlin.de/dc/{id}/full/full/0/default.jpg`. Размер `full/1200,` этот сервер отвечает 429; открывается `full/pct:25` и полный кадр.
   - Лицензия: у многих автографов произведение в общественном достоянии; в IIIF-манифесте отдельной метки лицензии может не быть. Не считать это автоматическим разрешением на коммерцию.
   - Загрузка: OAI-PMH <https://oai.sbb.berlin/?verb=ListIdentifiers&metadataPrefix=oai_dc&set=musiknoten>; рукописи отбирать по `setSpec` `musikhandschriften`. Это предпочтительный путь для немецких автографов.

5. **Gallica / BnF, музыкальные рукописи** — огромный корпус французских и европейских автографов (Дебюсси, Гайдн и др.). В департаменте музыки BnF около 50 000 рукописных партитур (не все оцифрованы). На Gallica в 2021 г. заявляли ~55 000 оцифрованных партитур всего (печать + рукопись); точное число только рукописей через SRU с этой сети получить нельзя (403 Cloudflare).
   - URL портала: <https://gallica.bnf.fr/> (с этой сети 403; страница существует). API IIIF: <https://api.bnf.fr/fr/api-iiif-de-recuperation-des-images-de-gallica> (200). Музыкальные данные: <https://api.bnf.fr/fr/explorer-les-donnees-des-collections-musicales>.
   - Формат: JPEG/PNG/TIFF, IIIF Presentation 2 + Image.
   - Лицензия: некоммерческое использование с подписью «Source gallica.bnf.fr / BnF»; для обучения ИИ — только некоммерческая академическая наука, с атрибуцией.
   - Загрузка: поиск SRU `https://gallica.bnf.fr/SRU` (`dc.type` manuscrit / musique); манифест `https://gallica.bnf.fr/iiif/ark:/12148/{ARK}/manifest.json`; изображение `.../f{n}/full/full/0/native.jpg`. Скрипт: Gallicality (<https://github.com/hugoschtr/gallicality/>). Запросы лучше с сети, которую Gallica не режет.

6. **Bayerische Staatsbibliothek / MDZ, Music Manuscripts** — физически ~72 000 музыкальных рукописей в фонде; оцифровано уже больше 1600 единиц (оценка 2013 г., с тех пор выросло). Автографы Орфа, ряда классиков, придворная музыка.
   - URL: <https://www.digitale-sammlungen.de/en/music-manuscripts-of-the-bavarian-state-library> (HTTP 200, но контент за Anubis; коллекция существует). Музыка в целом: <https://digitale-sammlungen.de/en/music> (200 / та же защита). IIIF: `https://api.digitale-sammlungen.de/iiif/presentation/v2/{id}/manifest`.
   - Формат: JPEG через IIIF Image/Presentation 2.1.
   - Лицензия: смотреть метку объекта в MDZ (часто CC BY-NC-SA или PD для старых рукописей).
   - Загрузка: IIIF по ID из каталога MDZ; массовый обход упирается в антибот. Паузы обязательны.

7. **Library of Congress, Music Treasures Consortium и коллекции Music Division** — агрегатор оцифрованных рукописей LoC и партнёров (Брамс, Бетховен, Шёнберг и др.). API 29.11.2026: **6892 объекта** в Music Treasures Consortium. Плюс отдельные коллекции (Copland ≈ 1000 единиц / ≈ 5000 изображений; Gershwin Treasures — десятки рукописей).
   - URL: <https://www.loc.gov/collections/music-treasures-consortium/> (200). JSON: `https://www.loc.gov/collections/music-treasures-consortium/?fo=json`. Copland: <https://www.loc.gov/collections/aaron-copland/> (200). API: <https://www.loc.gov/apis/json-and-yaml/>.
   - Формат: JPEG через IIIF Image, `https://tile.loc.gov/image-services/iiif/{identifier}/full/full/0/default.jpg`.
   - Лицензия: у большинства исторических рукописей нет известного ограничения авторского права США; проверять поле rights у объекта. Не все партнёрские материалы свободны.
   - Загрузка: JSON API коллекции (`fo=json`, пагинация) → IIIF `info` у ресурса → полный кадр. Ключ не нужен.

8. **Düben Collection (Uppsala University)** — барочная церковная и придворная музыка, в основном партии и партитуры XVII в., почерк переписчиков. Около **30 000** оцифрованных нотных листов.
   - URL каталога: <https://www2.musik.uu.se/duben/Duben.php> (200).
   - Формат: факсимиле в каталоге; часть объектов может быть в Alvin (<https://alvin-portal.org/>, 200) с IIIF 3.0 (`https://alvin.cora.epc.ub.uu.se/alvin/en/api/iiif`).
   - Лицензия: исторические источники в целом PD; уточнять у Uppsala/Alvin для каждого объекта.
   - Загрузка: сначала метаданные Düben Database, затем изображения из карточки или IIIF Alvin, если манифест есть. Готового единого дампа нет.

9. **Bach Digital** — сводный репозиторий источников семьи Баха. В литературе: порядка 5146 записей источников, из них ~2176 со сканами; у JS Bach в SBB — 355 рукописей / ~16 000 листов; проект сыновей Баха добавил ~24 311 страниц. 29.11.2026 сами порталы `www.bach-digital.de`, `bach-digital.de`, `bachdigital.dl.uni-leipzig.de` с этой машины не открылись (таймаут). Практический путь — SBB IIIF и IMSLP, где эти автографы уже лежат.
   - Канонический URL: <https://www.bach-digital.de/> (сейчас недоступен). Запасной доступ: SBB, набор музыки, и карточки IMSLP.
   - Формат / лицензия / загрузка: как у держателя (чаще SBB, PD).

10. **Beethoven-Haus Bonn, Digitales Archiv** — 2478 музыкальных и текстовых автографов внутри ~9990 оцифрованных документов. Очень нужный почерк, но права жёстче, чем у SBB/IMSLP.
    - URL: <https://www.beethoven.de/en/s/archiv-digi> (200).
    - Формат: сканы в Mirador (IIIF), есть PDF.
    - Лицензия: просмотр для некоммерции есть; перепубликация и коммерция только с разрешения. Для теста и обучения лучше дубли с SBB и IMSLP, если они есть.
    - Загрузка: поштучно с сайта; массовый харвест без разрешения не делать.

11. **Austrian National Library (ÖNB / ONB)** — крупные фонды музыкальных рукописей, включая оцифровку библиотеки Карла VI; записи уходят в RISM.
    - URL API: <https://api.onb.ac.at/> (200), IIIF: <https://iiif.onb.ac.at/api> (200). Image API 3: `https://api.onb.ac.at/iiif/image/v3/{id}/full/max/0/default.jpg`.
    - Формат: JPEG, IIIF 3.
    - Лицензия: смотреть метку объекта ÖNB (часто PD для XVIII–XIX вв.).
    - Загрузка: IIIF по PID из каталога / RISM.

12. **British Library, оцифрованные музыкальные рукописи** — в фонде 13 000+ томов музыкальных рукописей, оцифровано примерно 12% (~1560 томов, оценка доклада IAML). Каталог архивов: <https://searcharchives.bl.uk/> (200). Обзор: <https://www.bl.uk/collection/digitised-manuscripts-archives> (200). `https://iiif.bl.uk/` с этой сети 403.
    - Формат: сканы в viewer / IIIF, когда доступен.
    - Лицензия: у BL отдельные условия; не считать автоматическим PD. Многие средневековые кодексы — не CWMN.
    - Загрузка: поиск в Archives catalogue с фильтром IIIF; манифесты, когда сервер не режет. Массово — осторожно, ToS BL строгий.

13. **Schubert Digital / Schubert Online** — крупная коллекция автографов Шуберта. Старый адрес <https://schubert-online.at/activpage/index.php?lang=E> перенаправляет на <https://schubert-digital.at/schubert-online.html> (200). На IMSLP указано, что часть сканов с водяным знаком.
    - Формат: изображения на портале; не всегда IIIF.
    - Лицензия и водяные знаки: проверять; для обучения лучше без водяных знаков, если есть дубль в ÖNB/IMSLP.
    - Загрузка: поштучно, единого дампа нет.

14. **Bruckner Online** — автографы и печатные источники Брукнера.
    - URL: <https://www.bruckner-online.at/> (200).
    - Формат: цифровые факсимиле на портале.
    - Лицензия: смотреть сайт ÖAW / проект; многие автографы PD по сроку, оформление сайта — нет.
    - Загрузка: по карточкам произведения; массовый API не проверялся как стабильный.

15. **Juilliard Manuscript Collection** — 140 (иногда указывают 141) полностью оцифрованных автографов и важных рукописей (в т.ч. Бетховен, симфония № 9).
    - URL: <https://juilliardmanuscriptcollection.org/> (200).
    - Формат: высококачественные зум-изображения на сайте.
    - Лицензия: личное некоммерческое использование; копирование, перераспространение и коммерция только с явного разрешения Juilliard.
    - Загрузка: массовый харвест не делать. Для обучения брать дубли в PD (SBB, IMSLP, LoC), если они есть.

16. **e-manuscripta.ch (Zentralbibliothek Zürich и швейцарские библиотеки)** — оцифрованные рукописи, среди них ноты. IIIF Image 2.1 документирован.
    - URL: <https://www.e-manuscripta.ch/> (200). API: <https://www.e-manuscripta.ch/wiki/apiinfo> (200). Класс нот, пример: <https://www.e-manuscripta.ch/zuzcmi/nav/classification/50>. Картинка: `https://www.e-manuscripta.ch/i3f/v21/{VLID}/full/{width}/0/default.jpg`.
    - Формат: JPEG, IIIF.
    - Лицензия: по объекту (часто CC или PD).
    - Загрузка: IIIF по VLID из каталога. Это не миллион страниц, но удобный чистый API.

17. **Cambridge Digital Library, Music** — рукописи, в т.ч. лютневые табулатуры и отдельные партитуры.
    - URL: <https://cudl.lib.cam.ac.uk/collections/music> (200).
    - Формат: JPEG, IIIF CUDL.
    - Лицензия: по объекту Cambridge; не все свободны для ИИ.
    - Загрузка: IIIF-манифесты CUDL. Объём скромный относительно SBB/SLUB.

18. **Narodowy Instytut Fryderyka Chopina (NIFC), рукописи Шопена** — оцифрованные автографы и источники; проект «Chopin heritage in open access» заявлял 40 000+ объектов (не только ноты: письма, музейные предметы).
    - URL указателя рукописей: <https://chopin.nifc.pl/en/chopin/rekopisy> (200). Обзор открытого доступа: <https://nauka.nifc.pl/en/dziedzictwo-chopinowskie-w-otwartym-dostepie> (200).
    - Формат: сканы на портале NIFC.
    - Лицензия: уточнять на объекте; часть музейных прав может быть уже, чем PD самого текста произведения.
    - Загрузка: по каталогу рукописей; единого IIIF-дампа не подтверждено.

19. **Polona (Национальная библиотека Польши)** — оцифрованные ноты и рукописи, в т.ч. польские композиторы и автографы Шопена. В 2017 г. писали о 12 000+ музыкальных единицах; текущую цифру «только рукописи» с этой машины не сняли. IIIF: `https://polona.pl/iiif/item/{id}/manifest.json`.
    - URL: <https://www.polona.pl/> (200). Фильтр: рукописи / rękopisy muzyczne.
    - Формат: JPEG, IIIF.
    - Лицензия: по объекту Polona (часто PD для XIX в.).
    - Загрузка: поиск + IIIF-манифест.

20. **Internet Culturale, Fondo manoscritti musicali (BNCR Roma и другие итальянские библиотеки)** — итальянские нотные рукописи.
    - URL коллекции: <https://www.internetculturale.it/it/41/collezioni-digitali/26199/fondo-manoscritti-musicali-della-biblioteca-nazionale-centrale-di-roma> (200).
    - Формат: сканы на портале ICCU / Internet Culturale.
    - Лицензия: по учреждению-держателю.
    - Загрузка: карточки коллекции; массовый IIIF не везде однороден.

21. **Fondo de Música Tradicional (IMF-CSIC)** — полевые и архивные рукописные мелодии (Каталония и Испания). Это исходник FMT-M/FMT-C, но без публичной GT-разметки.
    - URL: <https://musicatradicional.imf.csic.es/documents> (200).
    - Формат: сканы документов на сайте.
    - Лицензия: архивные условия IMF-CSIC; не путать с CC размеченного датасета, которого в открытом доступе нет.
    - Загрузка: поштучно со страниц документов; готового дампа нет.

22. **Российские библиотеки (РНБ, РГБ, НЭБ, консерватории)** — важный домен для архива филармонии (почерки русских/советских переписчиков). С этой сети доступ плохой, поэтому объёмы не подтверждены заново, только по открытым описаниям.
    - НЭБ, «Русская музыка»: <https://rusneb.ru/collections/423_russkaya_muzyka/> — 403. В описаниях: десятки тысяч нотных копий, в основном из РГБ и РНБ, смесь печати и рукописей; часть PDF в свободном доступе.
    - РНБ, электронный каталог рукописей: <https://nlr.ru/manuscripts/RA1527/elektronnyiy-katalog> — с этой машины не открылся (таймаут). В описаниях есть оцифрованные нотные рукописи (порядка 2000 электронных документов отдела — не все ноты).
    - РГБ: <https://www.rsl.ru/> — не открылся.
    - СПб консерватория, каталог: <https://library.conservatory.ru/jirbis2/> (200). Отдел рукописей: около 10 000 единиц, оцифровка неполная; старый адрес <http://biblio.conservatory.ru/Structure/Manus/Manus.htm> не открылся.
    - Загрузка: когда сайт доступен из рабочей сети — выборочно PDF/JPEG из свободного контура НЭБ/РНБ. Массовый API не найден. В публичный репозиторий не выкладывать. Юридический статус советских рукописей часто не PD.

23. **Другие полезные порталы (меньший приоритет или уже покрыты агрегаторами)**
    - **Alvin** (Швеция): <https://alvin-portal.org/> (200), IIIF 3.0.
    - **KBR** (Королевская библиотека Бельгии): <https://www.kbr.be/en/> (200); нотные рукописи есть, качать через их viewer/IIIF и карточки IMSLP.
    - **Manuscriptorium**: <https://www.manuscriptorium.com/> (200). Больше текстовых кодексов, но музыкальные рукописи встречаются; часть страниц MusiCorpus как раз из Moravian Library.
    - **Internet Archive, music**: <https://archive.org/details/music> (200). Смесь печати, копий и редких рукописей; лицензии разные; удобный массовый API, но нужна жёсткая фильтрация «именно рукопись».
    - **Europeana, Music**: <https://www.europeana.eu/en/collections/topic/48-music> — с этой сети 403; агрегатор, файлы у держателей.
    - **BNE, Biblioteca Digital Hispánica**: <https://www.bne.es/es/catalogos/biblioteca-digital-hispanica> — 403 с этой сети.
    - **Morgan Library Digital Collections**: <https://digitalcollections.morganlibrary.org/> — не открылся (таймаут); известные автографы, права обычно строгие.

### Низкая ценность или не брать для массовой загрузки

- **CPDL / ChoralWiki** — десятки тысяч хоровых партитур, почти все современный набор, не рукописи. Для рукописного OMR почти бесполезно.
- **DIAMM** (Digital Image Archive of Medieval Music): <https://www.diamm.ac.uk/> — регистрация; скачивание, копирование и печать изображений запрещены соглашением. Для обучения InkNotes не использовать.
- **NMA / Digital Mozart Edition** — массовое скачивание запрещено.
- **Beethoven-Haus и Juilliard** — можно смотреть, нельзя без разрешения складывать в обучающий корпус, если нет PD-дубля.

---

## Как собирать и что не смешивать

1. Сначала добрать всё из группы A, чего ещё нет локально (BaroMuscima, HOMUS, Fornés, music-ocr-vectors, Measuring Polyphony, Cantus, Beethovens Werkstatt, Llinàs). MusiCorpus / Debussy / JAZZMUS / Polish / MUSCIMA++ уже в плане этапа 4. JAZZMUS и Polish по-прежнему только по заявке на Hugging Face.
2. Для самообучения без GT начинать с SLUB Hofmusik (OAI) и SBB `musiknoten` / `musikhandschriften` (OAI + IIIF): это самые чистые большие потоки CWMN-рукописей. Проба этого шага — `python manuscripts_iiif.py`, не больше 2000 страниц, файлы в `data/private`.
3. Дальше идти через RISM `has-iiif` + `source-type:manuscript` (54 276 источников), отбрасывая уже скачанные PPN/ARK и печатные издания.
4. IMSLP Category:Manuscripts — как дополнение и зеркало PD-автографов, не как первый харвест.
5. Gallica, BSB, LoC, Düben, ÖNB, Polona, NIFC — вторым эшелоном, с паузами и учётом NC-правил BnF.
6. Русские библиотеки — пробовать из сети, где НЭБ/РНБ открываются; с этой машины это не получилось.
7. Дедупликация обязательна: хеш изображения + идентификаторы RISM / PPN / ARK / IMSLP file ID.
8. В git и в публичный репозиторий сканы не класть. NC-лицензии (MUSCIMA, MusiCorpus, JAZZMUS, Polish, Gallica-для-ИИ) — только некоммерческое обучение.

## Грубая оценка объёма

- Группа A, публично скачивается: **14 коллекций** (из них 6 уже были в основном списке, 8 новых). Полных страниц обычной нотации с GT порядка **2 тысяч** (MusiCorpus 1309 + Debussy 101 + JAZZMUS 293 + Polish 117 + MUSCIMA++ 140; Baró пересекается с MUSCIMA). Плюс 239 современных рисунков, тысячи средневековых фолио с MEI/невмами и ~30 тысяч изолированных знаков. Ещё 3 набора (FMT, полные Capitan, Mozarteum) только по запросу.
- Группа B: **22 крупных коллекции / портала** плюс вторичные. Надёжно посчитанных страниц больше **1,15 млн** (почти все — SLUB Hofmusik 1,121 млн + Düben ~30 тыс.). Вместе с SBB (~7,5 тыс. рукописных дел), LoC (6892 объекта), IMSLP (27 143 карточки рукописей) и 54 276 рукописями с IIIF в RISM уникальный объём, за вычетом пересечений, грубо **1,5–3 млн страниц**. Точнее можно сказать только после дедупликации манифестов.
