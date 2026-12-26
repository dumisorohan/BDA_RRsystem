# Yelp Restaurant Recommendation System

Proiectul implementează un flux Apache Spark pentru pregătirea Yelp Open Dataset, analiză exploratorie, clustering de restaurante, clasificarea sentimentului din review-uri și compararea a patru metode de recomandare: popularitate, content-based, ALS și hibrid.

## Cerințe

- Windows 10/11, Python 3.15 și Java 17 sau mai nou.
- Dependențele Python sunt fixate în `requirements.txt`. Configurația verificată în acest proiect este Python 3.15.0, PySpark 4.3.0, Pandas 2.3.3, NumPy 2.5.5, Matplotlib 3.11.2, Seaborn 0.13.2, `python-docx` 1.2.0 și `python-pptx` 1.0.2.
- Spațiu suficient pentru fișierele Yelp, datele Parquet și modelele Spark. Rularea locală folosește până la 4 GB pentru driver; pentru datasetul complet sunt necesare memorie și spațiu suplimentare.

## Date de intrare

Pune fișierele Yelp în `data/raw/` cu numele:

- `yelp_academic_dataset_business.json`
- `yelp_academic_dataset_review.json`
- `yelp_academic_dataset_user.json`

`checkin.json` și `tip.json` nu sunt folosite de fluxul curent. Datele brute nu sunt incluse în repository.

## Instalare și rulare (PowerShell)

Din directorul proiectului:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --list-stages
.\.venv\Scripts\python.exe main.py
```

Rularea completă procesează datele și poate dura mult pe datasetul Yelp integral. Pentru a continua de la o etapă intermediară, folosește `--start-at` și, opțional, `--stop-after`, de exemplu:

```powershell
.\.venv\Scripts\python.exe main.py --start-at popularity --stop-after evaluation
```

Dacă antrenarea ALS s-a terminat, dar generarea recomandărilor a eșuat, reia fluxul folosind modelul salvat:

```powershell
.\.venv\Scripts\python.exe main.py --start-at als --reuse-als-model
```

Folosește această opțiune doar dacă modelul ALS și mapările ID salvate provin din partiția curentă `train_interactions`.

Etapele intermediare presupun că artefactele tuturor etapelor anterioare există și corespund aceleiași versiuni a datelor și codului. Rularea începe cu `clean` în mod implicit și **suprascrie** ieșirile generate din `data/processed`, `data/models`, `data/recommendations` și unele fișiere din `data/results`/`data/figures`; păstrează o copie a artefactelor pe care vrei să le conservi.

Testele automate se rulează astfel:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Ordinea și scopul etapelor

`main.py` oprește fluxul la prima eroare și lansează fiecare etapă într-un proces Python separat:

1. `02_data_cleaning.py` filtrează restaurantele și curăță review-urile/profilurile; review-urile fără text sunt păstrate pentru sarcinile de rating și recomandare.
2. `02b_interaction_split.py` agregă duplicatele pe pereche utilizator–restaurant și ține deoparte cea mai recentă interacțiune pentru fiecare utilizator cu minimum două restaurante distincte. Utilizatorii cu o singură interacțiune rămân doar în train.
3. `06_data_quality.py` scrie un raport de valori lipsă, duplicate, identificatori lipsă și ratinguri invalide și oprește fluxul dacă verificările structurale eșuează.
4. Scripturile `03_eda_restaurants.py`, `04_eda_users.py` și `05_eda_reviews.py` produc sumarizări și vizualizări.
5. `04_restaurant_clustering.py` antrenează clusteringul restaurantelor; `05_sentiment_analysis.py` antrenează clasificatorul de text.
6. Scripturile `06_popularity_recommender.py`, `07_content_based_recommender.py`, `08_collaborative_filtering.py` și `09_hybrid_recommender.py` generează recomandările folosind numai interacțiunile train.
7. `10_model_evaluation.py` compară listele recomandate cu interacțiunile held-out și scrie tabelul final.
8. `11_generate_reports.py` generează raportul final în Markdown/Word și prezentarea PowerPoint folosind numai fișierele rezultate din rularea respectivă.

`01_data_loading.py`, `00_test_spark.py`, `03c_data_validation.py` și `check_user_duplicates.py` sunt scripturi auxiliare/diagnostice; nu sunt pași necesari ai fluxului principal.

## Protocolul de evaluare

- Splitul este temporal per utilizator: cea mai recentă pereche utilizator–restaurant este held-out, iar interacțiunile mai vechi intră în train. Se agregă mai întâi eventualele review-uri repetate ale aceleiași perechi prin media ratingului și data cea mai recentă.
- Un item este relevant pentru ranking dacă ratingul held-out este de cel puțin 4 stele. `Precision@10`, `Recall@10` și `NDCG@10` sunt calculate pentru utilizatorii cu cel puțin un item relevant held-out; lista de recomandări reală a fiecărei metode este evaluată, nu doar review-urile din test.
- Popularitatea este un baseline global: se iau primii 100 de candidați, se elimină restaurantele cunoscute fiecărui utilizator și se reevaluează pozițiile înainte de Top-10. ALS și content-based generează liste personalizate; content-based limitează candidații la categorii preferate și la top 100 restaurante per categorie. Priorul item-ului content-based este o medie Bayesiană a ratingurilor și numărului de interacțiuni calculate exclusiv din train; câmpurile agregate `stars` și `review_count` din catalogul business nu sunt folosite la clasificarea candidaților.
- ALS folosește ratinguri explicite. `RMSE` și `MAE` sunt raportate numai pentru predicțiile ALS care au utilizatori și restaurante cunoscute în train. `ALS_prediction_coverage` arată proporția interacțiunilor test pentru care ALS a putut produce o predicție; item-urile complet noi nu pot fi prezise de ALS.
- Etichetele sentimentului sunt proxy-uri derivate din stele (1–2 negativ, 3 neutru, 4–5 pozitiv), nu adnotări umane independente. Rezultatele trebuie interpretate ca performanță față de aceste etichete slabe.

## Artefacte

- `data/processed/`: restaurante, review-uri, utilizatori și partițiile `train_interactions`/`test_interactions`.
- `data/figures/` și `data/results/`: grafice, rapoarte de calitate, predicții și `model_evaluation.csv`.
- `data/models/`: modele Spark antrenate.
- `data/recommendations/`: recomandările fiecărei metode.
- `reports/`: `final_report.md`, `final_report.docx` și `final_presentation.pptx`, generate de etapa `reports` după o evaluare completă.

Fișierele generate reflectă ultima rulare și nu trebuie prezentate ca rezultate reproductibile până când fluxul complet nu a fost rulat cu datele și versiunile documentate. Valorile metrice nu sunt incluse aici în avans; ele sunt produse de etapa de evaluare.