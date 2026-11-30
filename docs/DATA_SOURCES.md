# Источники данных для InkNotes

Проверено 29 ноября 2026 (America/Toronto). Ниже только открытые или свободно скачиваемые наборы; скан Шостаковича от друга сюда не входит. Официальный сайт CVC-MUSCIMA сейчас не открывается (таймаут/500) — рабочие зеркала на GitHub. Прямой файл DeepScoresV2 Complete на Zenodo иногда отвечает 403, страница DOI открывается.

## Этап 2. Детекция станов и знаков на странице

- [CVC-MUSCIMA Writer Identification](https://github.com/apacha/OMR-Datasets/releases/download/datasets/CVCMUSCIMA_WI.zip), 984 МБ, CC BY-NC-SA 4.0, 1000 серых + 1000 бинарных + 1000 без линеек (PNG), 50 почерков × 20 страниц (соло, хор, оркестр).
- [CVC-MUSCIMA Staff Removal](https://github.com/apacha/OMR-Datasets/releases/download/datasets/CVCMUSCIMA_SR.zip), 1,9 ГБ, CC BY-NC-SA 4.0, 12 000 бинарных страниц + маски линеек + страницы без линеек (аугментации).
- [CVC-MUSCIMA Multi-Condition Aligned](https://github.com/apacha/OMR-Datasets/releases/download/datasets/CVCMUSCIMA_MCA.zip), 1,65 ГиБ, CC BY-NC-SA 4.0, выровненные серые/бинарные/аугментированные страницы — удобно стыковать с разметкой MUSCIMA++.
- [Изображения 140 страниц MUSCIMA++](https://github.com/apacha/OMR-Datasets/releases/download/datasets/CVC_MUSCIMA_PP_Annotated-Images.zip), 7,7 МБ, CC BY-NC-SA 4.0, PNG тех страниц CVC-MUSCIMA, к которым есть символьная разметка.
- [MUSCIMA++ v2.0](https://github.com/OMR-Research/muscima-pp/releases/download/v2.0/MUSCIMA-pp_v2.0.zip), 10,6 МБ, CC BY-NC-SA 4.0, 140 страниц, 91 255 знаков: bbox, пиксельные маски, граф MuNG (XML); на [странице ÚFAL](https://ufal.mff.cuni.cz/muscima) это названо «v2.1», но проверенный архив — v2.0 (LINDAT-ссылка ведёт к v1.0).
- [MUSCIMA++ measure annotations](https://github.com/apacha/OMR-Datasets/releases/download/datasets/MUSCIMA-pp_v1.0-measure-annotations.zip), 264 КБ, CC BY-NC-SA 4.0, bbox станов и тактов в JSON и COCO.
- [DeepScoresV2 Dense](https://github.com/apacha/OMR-Datasets/releases/download/datasets/deep-scores-v2-dense.tar.gz), 742 МБ, CC BY 4.0, 1714 печатных страниц, 135 классов: обычные и ориентированные bbox, семантическая и instance-сегментация (для печатного детектора).
- [DeepScoresV2 Complete](https://doi.org/10.5281/zenodo.4012193), 80,9 ГБ, CC BY 4.0, 255 385 печатных страниц, те же типы разметки; файл: `https://zenodo.org/records/4012193/files/ds2_complete.tar.gz?download=1`.

## Этап 3. Предобучение чтению стана и страницы

- [PrIMuS](https://grfia.dlsi.ua.es/primus/packages/primusCalvoRizoAppliedSciences2018.tgz), 274 МБ, свободно для исследований (явной лицензии нет, цитировать статьи), 87 678 монодических инципитов: PNG + MEI + semantic + agnostic; страница: [grfia.dlsi.ua.es/primus](https://grfia.dlsi.ua.es/primus/).
- [Camera-PrIMuS](https://grfia.dlsi.ua.es/primus/packages/CameraPrIMuS.tgz), 2,44 ГБ, те же условия, те же инципиты с искажёнными «камерными» PNG + разметка.
- [GrandStaff (официальный архив)](https://grfia.dlsi.ua.es/musicdocs/grandstaff.tgz), 952 МБ, 53 882 фортепианных системы, PNG + Humdrum `**kern`; зеркало [Hugging Face](https://huggingface.co/datasets/PRAIG/grandstaff) 530 МБ, лицензия MIT.
- [Camera-GrandStaff](https://huggingface.co/datasets/PRAIG/camera-grandstaff), 506 МБ, лицензия на карточке не указана (то же семейство, что GrandStaff), 53 882 искажённых системы, изображение + транскрипция.
- [FP-GrandStaff](https://huggingface.co/datasets/PRAIG/fp-grandstaff), 208 МБ, MIT, 688 полных печатных страниц, изображение + транскрипция; доступ по заявке на HF.
- [OLiMPiC synthetic](https://github.com/ufal/olimpic-icdar24/releases/download/datasets/olimpic-1.0-synthetic.2024-02-12.tar.gz), 1,08 ГиБ, CC BY-SA 4.0, фортепианные системы: PNG + Linearized MusicXML + MusicXML (train/dev/test).
- [OLiMPiC scanned](https://github.com/ufal/olimpic-icdar24/releases/download/datasets/olimpic-1.0-scanned.2024-02-12.tar.gz), 215 МБ, CC BY-SA 4.0, те же форматы, только dev/test (сканы IMSLP).
- [GrandStaff-LMX](https://github.com/ufal/olimpic-icdar24/releases/download/datasets/grandstaff-lmx.2024-02-12.tar.gz), 65,4 МБ, CC BY-SA 4.0, MusicXML + LMX ко всем 53 882 системам GrandStaff (сами картинки — в архиве GrandStaff).
- [Quartets (SMT)](https://grfia.dlsi.ua.es/sheet-music-transformer/Quartets_dataset.tgz), 32,8 ГБ, лицензия явно не указана, 38 051 синтетическая система квартетов (Haydn/Mozart/Beethoven), PNG + `**kern`, в т.ч. «старая бумага».
- [Smashcima](https://github.com/OMR-Research/Smashcima), генератор (не готовый корпус), Apache-2.0, `pip install smashcima`; из MusicXML рисует рукописную страницу с масками, bbox, ключевыми точками и MuNG; стили берёт из MUSCIMA++ (значит, синтетика наследует CC BY-NC-SA 4.0).
- [Verovio](https://www.verovio.org/) + шрифт [Petaluma (SIL OFL)](https://github.com/steinbergmedia/petaluma): генератор печатных/«рукоподобных» страниц из MEI/MusicXML; Petaluma имитирует почерк, но форма знака не варьируется — для разнообразия лучше Smashcima.

## Этап 4. Настоящие рукописи для дообучения и теста

Полный каталог открытых рукописей, включая новые наборы с расшифровкой и библиотеки без неё: `docs/MANUSCRIPTS_ONLINE.md`. Сканы в git не кладутся.

```bash
python manuscripts_fetch.py all
python manuscripts_fetch.py musicorpus --download
python manuscripts_iiif.py --pages 1000
```

Первая команда собирает группу с расшифровкой в `data/raw/stage4/` и только проверяет заголовок MusiCorpus. Вторая сохраняет сам архив, около 14 ГиБ. Третья берёт пробу Берлина и Дрездена в `data/private`, не больше 2000 страниц. Обучение эти команды не начинают. Для разбора parquet Дебюсси нужен `pyarrow==16.1.0`.

Дообучение на этих рукописях — `notebooks/stage4_colab_standalone.ipynb`: данные качаются в `/content`, на Google Drive попадают только веса и метрики. Обмен с Sibelius и остальными форматами — `score_exchange.py`.

- [MusiCorpus v1.0](https://lindat.mff.cuni.cz/repository/handle/20.500.12800/1-6147), 14,1 ГиБ, CC BY-NC-SA 4.0 (смотреть LICENSE внутри частей), 1309 исторических/рукописных страниц, изображения + MusicXML и символьная разметка; прямая загрузка: [musicorpus_v1.0.zip](https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/handle/20.500.12800/1-6147/musicorpus_v1.0.zip?sequence=2&isAllowed=y).
- [Debussy OMR Full-Page](https://huggingface.co/datasets/HugoSchtr/debussy-omr-fullpage-lvl), ~246 МБ, CC BY 4.0, 101 полная страница автографов Дебюсси (JPEG + MusicXML); код: [GitHub](https://github.com/HugoSchtr/debussy-omr-ismir2026). Исходники с Gallica: для обучения ИИ у BnF отдельные правила (бесплатно только некоммерческая академическая наука, с атрибуцией).
- [Capitan / BimodalHandwrittenSymbols](https://github.com/apacha/OMR-Datasets/releases/download/datasets/BimodalHandwrittenSymbols.zip), 13,9 МБ, свободно для исследований (лицензия не указана), 10 230 рукописных знаков, 30 классов: патчи и траектории штрихов, не полные страницы.
- [JAZZMUS](https://huggingface.co/datasets/PRAIG/JAZZMUS), ~137 МБ, CC BY-NC 4.0 (у staff-level), 293 рукописные джазовые страницы + MusicXML/`**kern` и bbox станов; доступ на HF по заявке, не оркестр.
- [Digital Polish Scores](https://huggingface.co/datasets/PRAIG/polish-scores), 113 МБ, некоммерческое использование (заявка + галочка NC), 117 полных страниц, изображение + транскрипция; датасет из статей SMT, без заявки не скачивается.
- Mozarteum (101 страница из статей SMT++) публично не выложен, только по запросу авторам; в список загрузки не включать, пока не откроют.

## Этап 5. Сложные оркестровые рукописи композиторов

Сканы для теста и дообучения, не класть в публичный репозиторий. На IMSLP у всех ниже стоит Public Domain (V/V/V).

- [Бах, Matthäuspassion BWV 244, автограф](https://imslp.org/wiki/Matth%C3%A4uspassion,_BWV_244_(Bach,_Johann_Sebastian)), ~62 МБ / 183 с., Public Domain, двойной хор и оркестр, плотная барочная фактура, библейский текст красными чернилами (D-B Mus.ms. Bach P 25).
- [Бетховен, Симфония № 9, автограф](https://digital.staatsbibliothek-berlin.de/werkansicht/?PPN=PPN756658373), полный оркестровый автограф (~439 изображений), произведение в общественном достоянии; в IIIF-манифесте отдельной метки лицензии нет; трудночитаемый почерк, много станов, правки, хор в финале. IIIF: [manifest](https://content.staatsbibliothek-berlin.de/dc/PPN756658373/manifest).
- [Брамс, Симфония № 3 op. 90, автограф](https://imslp.org/wiki/Symphony_No.3,_Op.90_(Brahms,_Johannes)), цветные сканы LoC, Public Domain, плотная романтическая оркестровая партитура, много станов и голосов.
- [Моцарт, Die Zauberflöte K.620, автограф](https://imslp.org/wiki/Die_Zauberfl%C3%B6te,_K.620_(Mozart,_Wolfgang_Amadeus)), Public Domain, оперная партитура (D-B Mus.ms.autogr. Mozart W.A. 620): много станов, вокал и оркестр, разные фактуры.
- [Гайдн, Симфония Hob. I:86, автограф](https://imslp.org/wiki/Symphony_No.86_in_D_major,_Hob.I:86_(Haydn,_Joseph)), Public Domain, оркестровый автограф 1786 г. с Gallica (F-Pn Rés. Vm7 541); старая бумага XVIII в. Сама [страница Gallica](https://gallica.bnf.fr/ark:/12148/btv1b7400145s) существует, но с части сетей отвечает 403; некоммерческое использование с подписью «Source gallica.bnf.fr / BnF», для ИИ — только некоммерческая академическая наука.
- Дополнительно: [Бранденбургские концерты BWV 1046–1051, автограф](https://imslp.org/wiki/6_Brandenburg_Concertos_(Bach,_Johann_Sebastian)), Public Domain, 186 с., разные составы на одной рукописи (D-B Am.B 78).

## Краткие ограничения

- Лицензии NC (CVC-MUSCIMA, MUSCIMA++, MusiCorpus, JAZZMUS, Polish Scores и синтетика Smashcima на их стилях) — только некоммерческое обучение, с цитированием.
- NMA / Digital Mozart Edition для обучения не брать: массовое скачивание запрещено.
- Beethoven-Haus — просмотр для некоммерции есть, но перепубликация и коммерция только с разрешения; для теста лучше SBB и IMSLP.
- Сканы филармонии и Шостаковича использовать только локально, по договорённости с другом, в открытый репозиторий не выкладывать.
