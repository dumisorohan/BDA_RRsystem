# Sistem de recomandare restaurante Yelp — Raport final

## Rezumat executiv

Proiectul implementează un flux Spark pentru datele Yelp despre restaurante, review-uri și utilizatori. Produce analiză exploratorie, clustere de restaurante, un clasificator de sentiment cu etichete slabe și recomandări prin popularitate, content-based, ALS și o metodă hibridă.

Cea mai bună metodă după NDCG@10 pe setul held-out definit este **Popularity** (NDCG@10 = 0.001098). Rezultatul este descriptiv, bazat pe o singură separare temporală, nu pe un test de semnificație.

## Date și calitate

| Set de date | Rânduri | Chei duplicate | Rânduri cu chei lipsă | Ratinguri invalide |
|---|---:|---:|---:|---:|
| restaurants | 52268 | 0 | 0 | 0 |
| reviews | 4724471 | 0 | 0 | 0 |
| users | 1445984 | 0 | 0 | 0 |
| train_interactions | 3964180 | 0 | 0 | 0 |
| test_interactions | 597262 | 0 | 0 | 0 |

Review-urile fără text sunt păstrate în datele curățate comune pentru analiza ratingurilor și pentru recomandatoare. Etapa de sentiment filtrează separat textele goale.

## Flux de lucru și protocol de evaluare

1. Curățarea înregistrărilor de business, review și utilizator și păstrarea restaurantelor.
2. Agregarea perechilor repetate utilizator–restaurant; ultima interacțiune a fiecărui utilizator eligibil este ținută deoparte, iar utilizatorii cu o singură interacțiune rămân în antrenare.
3. EDA, selectarea numărului de clustere K-means prin silhouette pe un eșantion cu seed fix și antrenarea modelului final.
4. Antrenarea modelelor de sentiment, popularitate, content-based și ALS cu feedback explicit; content-based folosește categorii din catalog și un prior calculat numai din train, fără câmpurile stars/review_count agregate din catalog; scorurile recomandatoarelor sunt combinate pentru modelul hibrid.
5. Evaluarea listelor reale de recomandări la K=10. Ratingul held-out de cel puțin 4 este relevant; metricile de ranking sunt mediate peste utilizatorii cu cel puțin un item relevant în held-out.

## Rezultate EDA

- Restaurantele au rating mediu 3.52/5 și 87.3 review-uri per restaurant în medie.
- Categoria cea mai frecventă este Food (15472 restaurante din analiză); orașul cu cele mai multe restaurante este Philadelphia, PA (5852).
- Utilizatorii au în medie 3.27 review-uri de restaurante (mediană 1).
- Review-urile au rating mediu 3.79/5 și lungime medie 544.9 caractere; 0 au text gol sau lipsă.

## Clustering restaurante

Valorile candidate k au fost comparate pe eșantionul fix; valoarea aleasă este **4**, cu silhouette **0.448523**.

| Cluster | Restaurante | Media stelelor | Media review-urilor |
|---:|---:|---:|---:|
| 0 | 14093 | 2.45 | 24.5 |
| 1 | 13713 | 3.86 | 203.2 |
| 2 | 16153 | 4.02 | 19.7 |
| 3 | 8309 | 3.78 | 133.6 |

## Analiza sentimentului

Clasificatorul a obținut acuratețe **0.849881** și F1 ponderat **0.832273** pe o separare review-uri 80/20 cu seed fix (944411 rânduri de test). Etichetele sunt proxy-uri slabe din stele: 1–2 negativ, 3 neutru și 4–5 pozitiv; nu sunt adnotări independente ale sentimentului.

## Compararea recomandatoarelor

| Metodă | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Acoperire predicții ALS |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | n/a | n/a | 0.000227 | 0.002269 | 0.001098 | n/a |
| Content-based | n/a | n/a | 0.000159 | 0.001594 | 0.000763 | n/a |
| ALS | 1.823726 | 1.472388 | 0.000005 | 0.000046 | 0.000024 | 0.999963 |
| Hybrid | n/a | n/a | 0.000095 | 0.000950 | 0.000384 | n/a |

RMSE și MAE sunt raportate numai pentru ALS, deoarece acesta prezice ratinguri explicite. Baseline-ul de popularitate folosește un pool global ordonat de 100 de candidați și elimină item-urile cunoscute fiecărui utilizator înainte de Top-10. Generarea candidaților content-based este limitată la primele 100 de restaurante din fiecare dintre cel mult trei categorii preferate per utilizator. ALS nu poate scora utilizatori sau restaurante absente din indexul de antrenare.

Scorurile NDCG@10 pentru Content-based și Hybrid sunt, respectiv, 0.000763 și 0.000384. Metoda cu cea mai mare valoare din tabel este câștigătoarea pe această singură separare temporală.

## Limitări și interpretare

- Etichetele de sentiment derivate din stele introduc prin construcție dependență față de rating și măsoară acordul cu maparea stele–clasă.
- Evaluarea temporală ține deoparte o singură interacțiune recentă per utilizator eligibil; rezultatele se pot schimba cu alte date, praguri de relevanță sau politici de candidați.
- Acoperirea ALS scade pentru restaurantele held-out absente din train; comparația de ranking evaluează separat listele față de toți utilizatorii eligibili held-out.
- Hibridul combină scoruri normalizate din listele generate; ponderile fixe sunt o decizie de proiectare, nu au fost ajustate pe un set separat de validare.
- Check-in-urile și tips-urile Yelp nu sunt folosite în prezent. Rularea locală completă consumă resurse.

## Reproductibilitate și artefacte generate

Rulează `main.py` din rădăcina proiectului cu versiunile din `requirements.txt`. Pipeline-ul scrie date Parquet procesate, grafice, modele, recomandări, fișiere CSV de calitate/evaluare, acest raport și prezentarea. Fișierele generate reflectă datasetul și mediul exact folosite în rulare.
