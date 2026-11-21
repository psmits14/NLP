# Wyjaśnienie: `lab02_analiza_wlasnosci.ipynb` (zadanie 2, część II)

Ściąga do notebooka: co liczymy, jak, dlaczego tak i co z tego wyszło. Liczby pochodzą z pełnego przebiegu w Colabie (GPU), a pliki wynikowe są w `analiza/`.

---

## 1. O co chodzi w zadaniu

Badamy dwa polskie modele:

- **HerBERT-base** (`allegro/herbert-base-cased`): enkoder, widzi całe zdanie, 12 warstw, d = 768.
- **polish-GPT-2-medium** (`sdadas/polish-gpt2-medium`): dekoder, widzi tylko lewy kontekst, 24 warstwy, d = 1024.

Zadanie ma dwie części:

1. **Odtworzenie Ethayarajha (2019)**, czyli pytania „jak bardzo kontekstowe są reprezentacje?”: (a) anizotropia, (b) zależność od kontekstu (SelfSim, IntraSim, MEV).
2. **Parameter Projection (Dar i in., 2022)**: czytamy wagi głów uwagi bez przepuszczania danych, rzutując je na słownik.

---

## 2. Dane (część A)

**Zbiór:** `clarin-knext/wsd_polish_datasets`, plik `data/skladnica_sentences.jsonl`, czyli Składnica z anotacją sensów plWordNetu.

**Rozmiar:** 1277 dokumentów, 11 511 zdań, 134 tys. tokenów, z czego 30% ma przypisany sens. Zdania są krótkie (mediana 10 słów).

**Dlaczego ten zbiór:**
- Ethayarajh potrzebuje słów występujących w wielu kontekstach. Tutaj 3015 form ma co najmniej 5 kontekstów.
- Mamy sensy, więc możemy dodatkowo sprawdzić, czy zmiana wektora oznacza zmianę znaczenia (dodatek).

**Ustalenia:**
- „Słowo” to forma tekstowa małymi literami (np. *domu* i *dom* to dwa różne słowa).
- „Kontekst” to zdanie.
- Wylosowałyśmy 800 słów, każde w 5–10 kontekstach.

---

## 3. Zadanie 1: pojęcia

Dla każdego wystąpienia słowa bierzemy jego wektor z każdej warstwy. Jeśli tokenizer pociął słowo na kawałki, liczymy średnią wektorów kawałków. W GPT-2 dokładamy na początek token `<s>`, żeby pierwsze słowo zdania miało na co patrzeć.

| miara | intuicja | jak liczona |
|---|---|---|
| **anizotropia** | czy wszystkie wektory „patrzą w jedną stronę” | średni cosinus między losowymi wystąpieniami **różnych** słów (2000 wystąpień) |
| **SelfSim** | czy to samo słowo w różnych zdaniach ma podobny wektor | średni cosinus między wystąpieniami **tego samego** słowa |
| **IntraSim** | czy słowa jednego zdania upodabniają się do siebie | średni cosinus słowa ze średnim wektorem jego zdania (1500 zdań) |
| **MEV** | jaką część wariancji słowa wyjaśnia jeden wektor statyczny | σ₁² / Σσᵢ² z SVD macierzy wystąpień słowa (bez centrowania, jak w artykule) |

**Korekta o poziom bazowy (najważniejsza rzecz w tej części).** Jeśli dwa zupełnie niepowiązane słowa mają cosinus 0,74, to SelfSim 0,86 prawie nic nie znaczy. Dlatego:

- od SelfSim i IntraSim odejmujemy anizotropię danej warstwy,
- od MEV odejmujemy MEV losowych zestawów **różnych** słów o tej samej liczbie wystąpień.

Interpretujemy wersje **skorygowane**. Niska skorygowana SelfSim oznacza słowo silnie zależne od kontekstu.

**Dominujące wymiary.** Średni cosinus rozkładamy na wkłady poszczególnych wymiarów i sprawdzamy, ile dają 3 największe. Jeśli prawie wszystko, anizotropia jest artefaktem kilku wymiarów (*rogue dimensions*), a nie podobieństwem treści.

**Dodatek (sensy).** Dla 408 wieloznacznych lematów sprawdzamy:
- czy wystąpienia tego samego sensu są bliżej siebie niż wystąpienia różnych sensów,
- czy najbliższy sąsiad (1-NN, leave-one-out) ma ten sam sens. Porównujemy to z poziomem „zawsze zgaduj najczęstszy sens” (0,512).

---

## 4. Zadanie 1: wyniki

### 1a. Anizotropia

| | warstwa 0 | środek | przedostatnia | ostatnia |
|---|---|---|---|---|
| HerBERT | 0,055 | ~0,60 | 0,727 | **0,743** |
| GPT-2 | 0,126 | ~0,56 | 0,694 | **0,225** (po `ln_f`) |

- Osadzenia wejściowe są prawie izotropowe, a sieć szybko „ściska” wektory w jeden kierunek.
- GPT-2 jest anizotropowy już od warstwy 1 (0,72). Końcowa normalizacja `ln_f` mocno to zmniejsza, więc nie widzimy wartości 0,99 z angielskiego GPT-2.
- **3 wymiary dają 90–94% średniego cosinusa w HerBERT-cie** (wymiar 588 we wszystkich warstwach) **i 66–89% w GPT-2** (wymiary 29, 577, 471). Wniosek: surowy cosinus z górnych warstw jest mylący.

### 1b. Zależność od kontekstu

- **SelfSim (skorygowana)** maleje z głębokością w obu modelach, zgodnie z artykułem. HerBERT schodzi do 0,065 (warstwa 11), GPT-2 do 0,124 (warstwa 23). **Bardziej kontekstowy jest HerBERT**, odwrotnie niż w artykule. Prawdopodobna przyczyna: GPT-2 widzi tylko lewy kontekst, więc słowa z początku zdania mają prawie ten sam kontekst.
- **IntraSim (skorygowana)** jest dodatnia w obu modelach. W GPT-2 nie jest bliska zeru, inaczej niż w artykule.
- **IntraSim > SelfSim w górnych warstwach** (HerBERT od warstwy 2, GPT-2 od ok. 11). Słowo jest bliżej swojego zdania niż innych wystąpień samego siebie. W artykule było odwrotnie.
- **MEV:** surowe jest wysokie (0,8–0,97), bo mamy mało wystąpień na słowo. Po korekcie w górnych warstwach wektor statyczny wyjaśnia ok. 10% wariancji, co jakościowo zgadza się z artykułem.
- **Części mowy:**
  - w HerBERT-cie najbardziej kontekstowe są czasowniki i słowa funkcyjne, a najmniej rzeczowniki (zgodnie z artykułem),
  - w GPT-2 najbardziej kontekstowe są zaimki (*im, nich, mnie*), a najmniej formy otwierające zdanie (*przypomnijmy, spojrzał*). To ślad jednokierunkowej uwagi.

### Dodatek: kontekst a znaczenie

- 1-NN rośnie z głębokością: HerBERT do **0,590** (warstwa 11), GPT-2 do **0,578** (warstwa 14), wobec 0,512 dla najczęstszego sensu.
- Zysk jest mały w porównaniu ze spadkiem SelfSim. Większość zmienności wynikającej z kontekstu nie dotyczy znaczenia, tylko składni, tematu i sąsiadów.
- Na wykresach PCA wyraźnie rozdziela się tylko kilka sensów (np. *pani* jako forma grzecznościowa i jako „kobieta”). Sensy plWordNetu są bardzo drobne.

---

## 5. Zadanie 2: Parameter Projection

### Idea

Wyjście modułu uwagi to suma wkładów głów, a każdy wkład jest liniowy w wejściu. Macierze głowy możemy więc „przetłumaczyć” na słowa, mnożąc je z obu stron przez macierz osadzeń E (słownik × d):

- **M_VO = E · W_V · W_O · Eᵀ**: „jeśli głowa patrzy na token *x*, to podbija w wyjściu token *y*”.
- **M_QK = E · W_Q · W_Kᵀ · Eᵀ**: „token zapytania *x* zwraca uwagę na token klucza *y*”.

Dla każdej głowy bierzemy 50 par (x, y) o największej wartości. Tak wyglądają listy w załącznikach C.1 (VO) i C.2 (QK) artykułu.

### Implementacja

- **Wyciąganie wag głów:**
  - HerBERT ma `nn.Linear`, więc transponujemy wagi,
  - GPT-2 ma `Conv1D` z Q, K, V sklejonymi w `c_attn`, więc dzielimy je na 3 części.

  Następnie każdą macierz dzielimy na głowy (d_h = 64). Test na małym modelu potwierdza, że suma wkładów głów odtwarza wyjście uwagi (`True`).
- **Pamięć:** macierz 15 000 × 15 000 ma rząd ≤ 64, więc liczymy ją blokami jako (n × 64)·(64 × n) i trzymamy tylko najlepsze pary.
- **Słownik** ogranicza się do 15 000 najczęstszych tokenów z korpusu (oznaczenie **). Pary (x, x) są pominięte (oznaczenie *).
- **Zapis tokenów:**
  - w GPT-2 spacja na początku oznacza początek słowa,
  - w HerBERT-cie `~` na końcu oznacza, że słowo ma dalszy ciąg.

### Wskaźniki (do automatycznego wyboru głów)

| wskaźnik | znaczenie |
|---|---|
| kopiowanie | odsetek tokenów, dla których największa wartość w wierszu jest na przekątnej (x → x) |
| ten sam rdzeń | odsetek par z 50 o wspólnym początku ≥ 4 liter (np. odmiana: *głos → głosu*) |
| liczby | obie części pary to liczby |
| wielka litera | obie zaczynają się wielką literą |
| fragmenty słów | obie są kawałkami słów |

### Wyniki

**GPT-2: czytelne głowy ze wszystkich kategorii C.1, plus fleksja:**

| głowa | typ |
|---|---|
| L21 H2, L22 H6 | **fleksja**: *głos → głosu/głosów*, *rodzinie → rodziny* (w angielskim prawie nie występuje) |
| L23 H7 | odmiana imion: *Piotr ↔ Piotra*, *Tomek → Tom* |
| L13 H3, L21 H11 | **geografia**: *Francja ↔ Paryża, francuski*; *Rosja, Moskwa → rosyjskie* |
| L13 H12 | polskie imiona → *Warszawy, Wawel, Wisła, PRL, Mickiewicza* |
| L15 H4 | **rodzaj**: *jej, ją → kobieta, dziewczyna, nauczycielka* |
| L20 H3 | temat: *samochodem → kierowcy*, *śmigłowiec → pilotów* |
| L0 H11 | liczby: kolejne lata |
| L23 H0 (QK) | *A* patrzy na słowa otwierające zdanie, czyli śledzi granice zdań |

**HerBERT:** tylko kilka czytelnych głów (L11 H8 fleksja, L1 H3 lata), reszta to szum.

**Głębokość (GPT-2):** w dolnych warstwach dominują fragmenty słów, w górnych relacje całych słów (kopiowanie, wspólny rdzeń).

**Dlaczego GPT-2 wypada lepiej:**
- w GPT-2 ta sama macierz E jest wejściem i wyjściem modelu, a normalizacja jest przed warstwą (pre-LN), więc rzut na E dobrze oddaje to, co głowa robi,
- HerBERT ma normalizację po każdej warstwie (post-LN) i LayerNorm osadzeń, co psuje to założenie.

---

## 6. Pliki w `analiza/`

| plik | zawartość |
|---|---|
| `miary_warstwy_{bert,gpt2}.csv` | wszystkie miary z 1a/1b w każdej warstwie |
| `anizotropia.png`, `self_similarity.png`, `intra_similarity.png`, `mev.png` | wykresy 1a/1b (surowe i skorygowane) |
| `self_similarity_slowa_*.csv` | SelfSim każdego słowa i część mowy |
| `sensy_*.csv`, `sensy.png`, `sensy_pca_*.html` | dodatek o sensach (wykres PCA jest interaktywny, otwiera się w przeglądarce) |
| `parameter_projection_pary.csv` | top 50 par dla każdej głowy i macierzy (52 800 wierszy) |
| `parameter_projection_glowy.csv` | wskaźniki każdej głowy |
| `parameter_projection_przeglad.png` | wskaźniki w zależności od głębokości |

---

## 7. Pytania, które mogą paść

**Po co korekta o anizotropię?**
Bo w górnych warstwach nawet losowe słowa mają cosinus 0,6–0,7. Bez korekty mierzymy wspólny kierunek, a nie podobieństwo treści.

**Dlaczego GPT-2 ma tak niską anizotropię w ostatniej warstwie?**
Ostatnia warstwa w `hidden_states` jest po końcowej normalizacji `ln_f`, która przeskalowuje dominujące wymiary. Przedostatnia warstwa ma 0,69.

**Dlaczego surowe MEV jest tak wysokie, skoro w artykule było < 5%?**
Mamy 5–10 wystąpień na słowo, a SVD liczymy bez centrowania. Przy małej liczbie wystąpień MEV jest z natury wysokie, a wspólny kierunek dodatkowo je zawyża. Dlatego patrzymy na wersję skorygowaną.

**Czemu wyniki różnią się od artykułu (HerBERT bardziej kontekstowy, IntraSim > SelfSim)?**
Możliwe przyczyny:
- inny język z bogatą fleksją (słowo = forma, więc *domu* i *dom* to osobne słowa),
- krótkie zdania i niewiele kontekstów na słowo,
- słowo wliczone do średniej zdania w IntraSim,
- jednokierunkowa uwaga GPT-2,
- inne modele i inne dane.

**Czy wybór głów nie jest subiektywny?**
Częściowo tak. Dlatego pokazujemy głowy wybrane automatycznie (najwyższy wskaźnik), losowe oraz ręcznie wybrane. Pełne listy są w CSV.

**Co znaczy `~` i spacja w tokenach?**
`~` (HerBERT) oznacza, że słowo ma dalszy ciąg. Spacja na początku (GPT-2) oznacza początek słowa.

**Jak to się ma do części I?**
`<s>` HerBERT-a przed strojeniem nie grupował zdań według sentymentu. W ostatniej warstwie HerBERT-a wszystkie wektory są podobne, a 94% podobieństwa dają 3 wymiary, więc odległości nie niosą treści. Ostatnia warstwa GPT-2 po `ln_f` jest prawie izotropowa, więc różnice treści są lepiej widoczne.

---

## 8. Ograniczenia

- Mały korpus i 5–10 kontekstów na słowo.
- Mało słów funkcyjnych wśród wylosowanych (17 przyimków, 5 spójników), więc średnie dla tych grup są niepewne.
- Sensy plWordNetu są bardzo drobne, a część anotacji jest wątpliwa.
- W zadaniu 2 słownik ograniczony do 15 000 tokenów z korpusu, a 50 par to znikoma część macierzy.
- Wskaźniki są zgrubne (np. „wspólny rdzeń” to po prostu wspólny początek).
