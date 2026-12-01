# Document AI — schede di riparazione compilate a mano

> **Caso di studio.** Qui c'è la ricerca: dati sintetici, confronto fra modelli, fine-tuning e risultati misurati.
> La versione **prodotto**, configurabile per qualsiasi modulo con un file YAML, con app di revisione e API FastAPI, è in
> [document-ai](https://github.com/massimiliano-cantore/document-ai).

Estrazione automatica dei dati da schede di riparazione **scansionate e compilate a mano** (fronte e retro),
con un modello vision-language **gratuito e locale** (Qwen2.5-VL-7B su GPU Kaggle T4) e un'accuratezza
**misurata campo per campo**.

Il progetto nasce da un caso reale (gestione resi e riparazioni di un produttore di sistemi di accesso).
Per pubblicarlo senza esporre documenti, clienti o codici reali, tutto quello che è nel repository è **sintetico**:
l'azienda *KYROS ACCESS* è fittizia e le schede sono generate. I documenti reali sono usati solo in privato.

## Il problema
Ogni scheda ha una parte stampata (numero riparazione, cliente, articolo, date) e una parte scritta a mano da tecnici diversi:
seriale, tempo di riparazione, firmware, una tabella di componenti sostituiti (codice, descrizione, intervento, causa, pezzi)
con "idem" scritti come `n` o virgolette, e note libere sul retro. Grafie diverse, stampatello irregolare, 4 "aperti", 7 con la stanghetta.

## 1. Generatore di schede sintetiche realistiche
`generator/genera_schede.py` produce PDF di 2 pagine + la **verità** in JSON.
La scrittura a mano non usa font: è composta con **inchiostro vero**, parole e caratteri ritagliati da ~260 schede reali
(1.530 ritagli trascritti, 482 parole, glifi per quasi tutto l'alfabeto e le cifre), con effetto scansione (rotazione, rumore, JPEG).
La raccolta dei ritagli resta privata e non è nel repository.

## 2. Pipeline di estrazione
1. **Lettura della pagina intera** (`esegui_qwen.py`): Qwen2.5-VL-7B legge fronte e retro e restituisce un JSON con schema fisso (`prompt.py`).
2. **Riparazione del JSON** (`ripara_json.py`) quando il modello sbaglia la sintassi.
3. **Correzione con il catalogo** (`correggi.py`): separa causa e intervento, risolve gli idem e aggancia codice + descrizione
   alla voce di catalogo più vicina a entrambe le letture (nel mondo reale il catalogo ricambi è nel gestionale).
4. **Seconda lettura mirata** (`esegui_campi.py` + `unisci_campi.py`): i campi liberi (seriale, date, tempo, firmware) vengono ritagliati,
   ingranditi e riletti due volte; si vota fra le tre letture scartando quelle che violano il formato.
   **Se le letture non coincidono il campo viene segnalato come incerto** e va a revisione umana.
5. **Valutazione** (`valuta.py`): accuratezza per campo, schede perfette, errori intercettati dalla segnalazione.

## Risultati (100 schede sintetiche di test, Qwen2.5-VL-7B, ~65 s/scheda su Kaggle T4, costo 0)

| | Solo modello | + catalogo | + seconda lettura |
|---|---|---|---|
| Campi stampati | 100% | 100% | 100% |
| Campi scritti a mano | 56% | 84% | **85%** |
| Codice componente | 23% | 95% | **95%** |
| Intervento / causa | 14% / 41% | 89% / 74% | **89% / 74%** |
| Data produzione / eseguito il | 61% / 81% | = | **73% / 85%** |
| Firmware | 82% | = | **87%** |
| Seriale | 28% | = | **32%** |
| Parole delle note ritrovate | 72% | = | **72%** |
| **Errori segnalati come incerti** | 8% | 29% | **70%** |

**Lettura dei risultati.** Lo stampato è risolto. Dove esiste un vocabolario chiuso (catalogo) l'errore di lettura si recupera quasi tutto.
I campi numerici liberi scritti a mano (il seriale soprattutto) restano il limite di un modello 7B: la risposta del sistema è
**sapere quando non sa**. Con la segnalazione, 7 errori su 10 vengono indirizzati a un controllo umano, invece di finire nel database.

### Confronto con modelli a pagamento (Claude via API, stesse 100 schede, stesso prompt e stessa valutazione)

| | **Qwen2.5-VL-7B + pipeline** | Claude Haiku 4.5 + catalogo | Claude Sonnet 5 + catalogo |
|---|---|---|---|
| Costo per 100 schede | **$0** (GPU gratuita Kaggle) | $0,60 | $2,25 |
| Secondi per scheda | 55 | **4** | 8 |
| Campi stampati | **100%** | **100%** | 98% |
| Campi scritti a mano | 85% | 75% | **86%** |
| Codice componente | **95%** | 83% | 89% |
| Seriale | 32% | 3% | **40%** |
| Parole delle note ritrovate | 72% | 52% | **92%** |
| Schede perfette | 7 | 0 | **22** |
| **Errori segnalati come incerti** | **70%** | 54% | 33% |

Sonnet 5 è il lettore migliore (soprattutto sul testo libero delle note), a circa 2 centesimi a scheda; su 2 schede su 100
non ha prodotto il JSON (contate come errate). Il modello gratuito da 7B, con catalogo, seconda lettura e voto a maggioranza,
lo eguaglia sui campi scritti a mano e intercetta il doppio degli errori. Predizioni e report in `risultati/confronto_claude/`,
script in `estrazione/esegui_claude.py`.

### Fine-tuning di Qwen sulle schede sintetiche (QLoRA, Unsloth, Kaggle T4)

800 schede sintetiche nuove (mai usate nel test), 1 epoca, LoRA r=16 su visione e linguaggio, immagini 896×1267,
4,8 ore su una T4 gratuita. Stesse 100 schede di test, stessa valutazione, **una sola lettura senza pipeline**:

| | Qwen base + pipeline | **Qwen addestrato (solo modello)** | Claude Sonnet 5 + catalogo |
|---|---|---|---|
| Campi scritti a mano | 85% | **96%** | 86% |
| Codice componente | 95% | 94% | 89% |
| Seriale | 32% | **73%** | 40% |
| Parole delle note ritrovate | 72% | **99%** | 92% |
| Schede perfette | 7 | **48** | 22 |
| Errori segnalati come incerti | **70%** | 0% | 33% |
| Costo per 100 schede | $0 | $0 | $2,25 |

**Lettura onesta.** Sulle schede sintetiche il modello addestrato batte tutti, ma il test viene dallo stesso generatore
dell'addestramento: misura quanto il modello ha imparato *questo* modulo, non quanto generalizza. E ha perso la capacità di
dubitare: legge con sicurezza anche quando sbaglia, quindi la segnalazione va ricostruita (es. confronto con il modello base).
La prova vera è sui documenti reali: in una validazione privata (schede reali non pubblicabili, mai viste in addestramento)
il solo addestramento sintetico migliora poco; aggiungendo all'addestramento schede reali etichettate da un modello più grande
(distillazione, ~10 $ di etichettatura) il 7B gratuito si avvicina a Sonnet sui campi principali, restando sotto sul testo libero.
Conclusione: buono come **assistente con revisione umana**, non ancora per l'inserimento automatico. Script in `finetune/`,
report in `risultati/finetune/`.

## Confronto di 5 modelli su schede reali (validazione privata)

Le schede sintetiche servono a sviluppare e pubblicare il progetto, ma la prova che conta è sui documenti veri.
Ho quindi misurato 5 modelli su **99 schede di riparazione reali** di un'azienda manifatturiera, compilate a mano da
tecnici diversi (moduli di due versioni, 2023-2025). Ogni scheda è stata trascritta e verificata a mano per avere il
risultato corretto. Le schede, i nomi e i codici reali **non sono pubblicati**: qui ci sono solo i risultati aggregati.

**Metodo**
- Stesso prompt per tutti i modelli (`estrazione/prompt.py`, versione per il modulo reale), stesse immagini (fronte e retro).
- Valutazione campo per campo, confronto esatto dopo normalizzazione di maiuscole, spazi e punteggiatura.
- Righe della tabella abbinate alla riga vera più simile; "codice + catalogo" = codice agganciato alla voce più vicina
  del catalogo ricambi dell'azienda (come avviene nel sistema reale).
- Nessuna delle 99 schede è stata usata per l'addestramento dei modelli Qwen.

| Campo (99 schede reali) | olmOCR-2 7B | Qwen2.5-VL 7B addestrato v1 | Qwen2.5-VL 7B addestrato v2 | Claude Sonnet | Claude Opus |
|---|---|---|---|---|---|
| Prodotto il | 34/67 | 47/67 | 51/67 | 51/67 | **61/67** |
| Seriale | 15/33 | 22/33 | 20/33 | 24/33 | **25/33** |
| Tempo di riparazione | 37/45 | 42/45 | 42/45 | 40/45 | **43/45** |
| Firmware | 18/39 | 31/39 | 31/39 | 29/39 | **35/39** |
| Note (testo libero) | 6/74 | 14/74 | 16/74 | **47/74** | 41/74 |
| Righe della tabella trovate | 186/203 (521 lette) | 190/203 | 194/203 | **203/203** | **203/203** |
| Codice ricambio | 30% | 46% | 50% | **71%** | 68% |
| Codice + catalogo | 37% | 54% | 58% | **77%** | 72% |
| Motivo | 9% | 47% | 51% | 73% | **81%** |
| Descrizione | 35% | 61% | 64% | 77% | **86%** |
| Costo | 0 (GPU propria) | 0 | 0 | ~2 cent/scheda | più alto di Sonnet |

**Cosa emerge**
1. **I benchmark pubblici non bastano.** olmOCR-2 è tra i migliori sulla scrittura a mano in prosa, ma su un modulo con
   tabelle spezza le celle e mescola le colonne: legge 521 righe al posto di 203 e il motivo è giusto solo nel 9% dei casi.
2. **Addestrare sul modulo conta più della notorietà del modello.** Un 7B gratuito addestrato sui moduli dell'azienda
   (distillazione da un modello più grande + correzioni umane) batte l'OCR generico su tutti i campi.
3. **Nessun modello vince su tutto.** Sonnet è il più preciso sui codici e sulle note, Opus su date, motivi e descrizioni.
4. **L'affidabilità la dà il sistema.** Verifica dei codici sul catalogo e segnalazione dei campi incerti: la persona
   controlla solo quelli. Architettura consigliata per l'uso aziendale: un modello a pagamento come lettore principale,
   un secondo modello come "seconda opinione" sui soli campi incerti, il modello locale addestrato come opzione per chi
   non vuole che i documenti escano dall'azienda.

*Limiti:* 99 schede di un solo tipo di modulo; i risultati vanno rimisurati sui documenti di ogni nuovo caso d'uso.




## Limiti e prossimi passi
- Numeri misurati su schede sintetiche. La pipeline è stata validata in privato su un campione di schede reali (non pubblicabili): stampati letti al 100%; sulla parte a mano, quando due modelli gratuiti (Qwen2.5-VL-7B e Qwen3-VL-8B) concordano la lettura è quasi sempre corretta, e il disaccordo diventa il segnale per il controllo umano.
- Seriale: difficile per i modelli generici (max 40%); il fine-tuning lo porta al 73% sulle sintetiche.
- La segnalazione è ancora prudente (molti campi corretti segnalati): da calibrare.

## 3. Analisi dei resi e previsione

🔗 **Demo online:** https://kyros-resi-dashboard.streamlit.app/

Una volta estratte, le schede finiscono in un database. `analisi/` lavora su un database **sintetico** di ~7.400 rientri
(2022-2026) che imita la forma di un archivio reale: stagionalità (agosto chiuso), pochi clienti che pesano molto,
tempi di lavorazione, esiti e anche gli **errori tipici dell'inserimento manuale**.

- `genera_db.py` crea il database SQLite (clienti, articoli, rientri, pezzi sostituiti).
- `analisi.py` pulisce i dati e produce il report: righe copiate due volte, esiti scritti male ("speditp"),
  date impossibili (arrivo nel futuro, chiusura prima dell'arrivo), mesi finali non ancora caricati.
- `previsione.py` prevede i rientri dei prossimi 6 mesi. Tre modelli (ingenuo stagionale, media stagionale,
  Holt-Winters) sono confrontati su un backtest onesto: ogni mese degli ultimi 12 previsto con i soli dati precedenti.
  Vince il più accurato; errore medio ~23 rientri/mese (~18%).
- `app.py` è la dashboard Streamlit con filtri per anno e famiglia di prodotto.

Stessa pipeline eseguita in privato sull'archivio reale: i numeri chiave hanno lo stesso ordine di grandezza e la
pulizia ha trovato problemi veri (date nel futuro, chiusure prima dell'arrivo, mesi non aggiornati).
Una lezione utile: righe "identiche" non sono sempre doppioni — pezzi uguali dello stesso reso hanno ciascuno la
propria scheda, quindi il numero di scheda fa parte della chiave.

![dashboard](analisi/report/dashboard.png)

## 4. Assistente: domande in italiano sull'archivio resi

Una chat (pagina **Assistente** della demo) a cui chiedere, per esempio, *"quali componenti si sostituiscono più spesso
sulle serrature?"* o *"quanti rientri prevedi per le centraline nei prossimi 3 mesi?"*.

- **Agente con strumenti** (`analisi/agente.py`): il modello linguistico non vede i dati, vede solo lo schema del database.
  Decide da solo quali strumenti usare: `esegui_sql` (query SQLite in **sola lettura**: scritture e query multiple
  vengono bloccate) e `previsione_rientri` (stesso modello della dashboard, filtrabile per famiglia, articolo o cliente,
  da 1 a 12 mesi, con intervallo probabile). Se una query fallisce, l'errore torna al modello che la corregge.
- **Trasparenza**: sotto ogni risposta la chat mostra le query eseguite e i risultati usati.
- **Modello gratuito**: LLM open source servito da Groq (scelto in automatico tra quelli disponibili), interfaccia
  compatibile OpenAI, quindi sostituibile con qualsiasi altro fornitore.
- **Valutazione** (`analisi/valuta_agente.py`): 15 domande con risposta calcolata a mano in SQL; una risposta è giusta
  solo se contiene il valore esatto. Risultato: **15/15**. Alla prima esecuzione erano 12/15: due errori derivavano da
  una descrizione ambigua dello schema (rientro "aperto", rientri vs pezzi), corretta; il terzo era un formato di data
  non riconosciuto dal controllo. È un test piccolo: misura le domande tipiche, non garantisce l'assenza di errori.

## Struttura
```
generator/    genera_schede.py, inchiostro_reale.py, mano_tratti.py
estrazione/   prompt.py, schema.py, esegui_qwen.py, esegui_campi.py, ripara_json.py, correggi.py, unisci_campi.py, valuta.py, catalogo.json
risultati/    report JSON delle tre fasi, confronto_claude/, finetune/
finetune/     finetune_kaggle.py (genera / train / test), prepara_train.py
analisi/      genera_db.py, analisi.py, previsione.py, app.py (menu), dashboard.py, assistente.py, agente.py, valuta_agente.py, report/
```
