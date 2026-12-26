import csv
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Inches as DocxInches
from docx.shared import Pt as DocxPt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "data" / "results"
REPORTS_DIR = BASE_DIR / "reports"
REQUIRED_RESULTS = [
    RESULTS_DIR / "data_quality_report.csv",
    RESULTS_DIR / "cluster_model_selection.csv",
    RESULTS_DIR / "cluster_characteristics.csv",
    RESULTS_DIR / "sentiment_metrics.csv",
    RESULTS_DIR / "model_evaluation.csv"
]
EDA_RESULT_PATHS = {
    "restaurants": RESULTS_DIR / "restaurant_general_statistics.csv",
    "categories": RESULTS_DIR / "top_15_restaurant_categories.csv",
    "cities": RESULTS_DIR / "top_15_cities.csv",
    "users": RESULTS_DIR / "user_general_statistics.csv",
    "reviews": RESULTS_DIR / "review_general_statistics.csv",
    "review_text": RESULTS_DIR / "review_text_statistics.csv"
}
REQUIRED_RESULTS.extend(EDA_RESULT_PATHS.values())


def read_csv_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_eda_summary():
    rows = {
        name: read_csv_rows(path)
        for name, path in EDA_RESULT_PATHS.items()
    }
    empty_files = [name for name, values in rows.items() if not values]
    if empty_files:
        raise ValueError(
            "EDA result files are empty: " + ", ".join(empty_files)
        )
    return {
        name: values[0]
        for name, values in rows.items()
    } | {
        "leading_category": rows["categories"][0],
        "leading_city": rows["cities"][0]
    }


def display_number(value, decimals=6):
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_eda_findings(eda):
    if not eda:
        return []
    return [
        "Restaurantele au rating mediu "
        f"{display_number(eda['restaurants']['average_rating'], 2)}/5 și "
        f"{display_number(eda['restaurants']['average_reviews'], 1)} review-uri per restaurant în medie.",
        "Categoria cea mai frecventă este "
        f"{eda['leading_category']['category']} "
        f"({eda['leading_category']['count']} restaurante din analiză); "
        f"orașul cu cele mai multe restaurante este {eda['leading_city']['location']} "
        f"({eda['leading_city']['count']}).",
        "Utilizatorii au în medie "
        f"{display_number(eda['users']['average_restaurant_reviews'], 2)} review-uri "
        f"de restaurante (mediană {eda['users']['median_reviews']}).",
        "Review-urile au rating mediu "
        f"{display_number(eda['reviews']['average_rating'], 2)}/5 și lungime medie "
        f"{display_number(eda['review_text']['average_text_length'], 1)} caractere; "
        f"{eda['review_text']['empty_or_missing_text']} au text gol sau lipsă."
    ]


def build_report_content(quality, cluster_selection, cluster_summary,
                         sentiment, evaluation, eda=None):
    quality_by_name = {row["dataset"]: row for row in quality}
    best_cluster = max(
        cluster_selection,
        key=lambda row: float(row["silhouette"])
    )
    best_ranked_model = max(
        evaluation,
        key=lambda row: float(row["NDCG@10"])
    )
    evaluation_by_name = {row["model"]: row for row in evaluation}
    content_ndcg = float(evaluation_by_name["Content-based"]["NDCG@10"])
    hybrid_ndcg = float(evaluation_by_name["Hybrid"]["NDCG@10"])
    lines = [
        "# Sistem de recomandare restaurante Yelp — Raport final",
        "",
        "## Rezumat executiv",
        "",
        "Proiectul implementează un flux Spark pentru datele Yelp despre restaurante, "
        "review-uri și utilizatori. Produce analiză exploratorie, clustere de restaurante, "
        "un clasificator de sentiment cu etichete slabe și recomandări prin popularitate, "
        "content-based, ALS și o metodă hibridă.",
        "",
        "Cea mai bună metodă după NDCG@10 pe setul held-out definit este "
        f"**{best_ranked_model['model']}** (NDCG@10 = "
        f"{display_number(best_ranked_model['NDCG@10'])}). Rezultatul este descriptiv, "
        "bazat pe o singură separare temporală, nu pe un test de semnificație.",
        "",
        "## Date și calitate",
        "",
        "| Set de date | Rânduri | Chei duplicate | Rânduri cu chei lipsă | Ratinguri invalide |",
        "|---|---:|---:|---:|---:|"
    ]
    for name in ("restaurants", "reviews", "users", "train_interactions",
                 "test_interactions"):
        row = quality_by_name.get(name)
        if row:
            lines.append(
                f"| {name} | {row['row_count']} | {row['duplicate_id_count']} | "
                f"{row['null_id_row_count']} | {row['invalid_rating_count']} |"
            )
    lines.extend([
        "",
        "Review-urile fără text sunt păstrate în datele curățate comune pentru analiza "
        "ratingurilor și pentru recomandatoare. Etapa de sentiment filtrează separat textele goale.",
        "",
        "## Flux de lucru și protocol de evaluare",
        "",
        "1. Curățarea înregistrărilor de business, review și utilizator și păstrarea restaurantelor.",
        "2. Agregarea perechilor repetate utilizator–restaurant; ultima interacțiune a "
        "fiecărui utilizator eligibil este ținută deoparte, iar utilizatorii cu o singură "
        "interacțiune rămân în antrenare.",
        "3. EDA, selectarea numărului de clustere K-means prin silhouette pe un eșantion "
        "cu seed fix și antrenarea modelului final.",
        "4. Antrenarea modelelor de sentiment, popularitate, content-based și ALS cu feedback "
        "explicit; content-based folosește categorii din catalog și un prior calculat numai "
        "din train, fără câmpurile stars/review_count agregate din catalog; scorurile "
        "recomandatoarelor sunt combinate pentru modelul hibrid.",
        "5. Evaluarea listelor reale de recomandări la K=10. Ratingul held-out de cel puțin "
        "4 este relevant; metricile de ranking sunt mediate peste utilizatorii cu cel puțin "
        "un item relevant în held-out.",
        "",
        "## Rezultate EDA",
        "",
        *[f"- {finding}" for finding in format_eda_findings(eda)],
        "",
        "## Clustering restaurante",
        "",
        f"Valorile candidate k au fost comparate pe eșantionul fix; valoarea aleasă este "
        f"**{best_cluster['k']}**, cu silhouette "
        f"**{display_number(best_cluster['silhouette'])}**.",
        "",
        "| Cluster | Restaurante | Media stelelor | Media review-urilor |",
        "|---:|---:|---:|---:|"
    ])
    for row in cluster_summary:
        lines.append(
            f"| {row['cluster']} | {row['restaurants']} | "
            f"{display_number(row['average_rating'], 2)} | "
            f"{display_number(row['average_reviews'], 1)} |"
        )
    sentiment_row = sentiment[0]
    lines.extend([
        "",
        "## Analiza sentimentului",
        "",
        f"Clasificatorul a obținut acuratețe **{display_number(sentiment_row['accuracy'])}** "
        f"și F1 ponderat **{display_number(sentiment_row['weighted_f1'])}** pe o separare "
        f"review-uri 80/20 cu seed fix ({sentiment_row['test_rows']} rânduri de test). "
        "Etichetele sunt proxy-uri slabe din stele: 1–2 negativ, 3 neutru și 4–5 pozitiv; "
        "nu sunt adnotări independente ale sentimentului.",
        "",
        "## Compararea recomandatoarelor",
        "",
        "| Metodă | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Acoperire predicții ALS |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ])
    for row in evaluation:
        lines.append(
            f"| {row['model']} | {display_number(row['RMSE'])} | "
            f"{display_number(row['MAE'])} | "
            f"{display_number(row['Precision@10'], 6)} | "
            f"{display_number(row['Recall@10'], 6)} | "
            f"{display_number(row['NDCG@10'], 6)} | "
            f"{display_number(row['ALS_prediction_coverage'], 6)} |"
        )
    lines.extend([
        "",
        "RMSE și MAE sunt raportate numai pentru ALS, deoarece acesta prezice ratinguri "
        "explicite. Baseline-ul de popularitate folosește un pool global ordonat de "
        "100 de candidați și elimină item-urile cunoscute fiecărui utilizator înainte de Top-10. "
        "Generarea candidaților content-based este limitată la primele 100 de restaurante "
        "din fiecare dintre cel mult trei categorii preferate per utilizator. ALS nu poate "
        "scora utilizatori sau restaurante absente din indexul de antrenare.",
        "",
        "Scorurile NDCG@10 pentru Content-based și Hybrid sunt, respectiv, "
        f"{content_ndcg:.6f} și {hybrid_ndcg:.6f}. Metoda cu cea mai mare valoare "
        "din tabel este câștigătoarea pe această singură separare temporală.",
        "",
        "## Limitări și interpretare",
        "",
        "- Etichetele de sentiment derivate din stele introduc prin construcție dependență "
        "față de rating și măsoară acordul cu maparea stele–clasă.",
        "- Evaluarea temporală ține deoparte o singură interacțiune recentă per utilizator "
        "eligibil; rezultatele se pot schimba cu alte date, praguri de relevanță sau politici de candidați.",
        "- Acoperirea ALS scade pentru restaurantele held-out absente din train; comparația "
        "de ranking evaluează separat listele față de toți utilizatorii eligibili held-out.",
        "- Hibridul combină scoruri normalizate din listele generate; ponderile fixe sunt o "
        "decizie de proiectare, nu au fost ajustate pe un set separat de validare.",
        "- Check-in-urile și tips-urile Yelp nu sunt folosite în prezent. Rularea locală completă consumă resurse.",
        "",
        "## Reproductibilitate și artefacte generate",
        "",
        "Rulează `main.py` din rădăcina proiectului cu versiunile din `requirements.txt`. "
        "Pipeline-ul scrie date Parquet procesate, grafice, modele, recomandări, fișiere "
        "CSV de calitate/evaluare, acest raport și prezentarea. Fișierele generate reflectă "
        "datasetul și mediul exact folosite în rulare.",
        ""
    ])
    return "\n".join(lines)


def add_docx_table(document, headers, rows):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for cell, header in zip(table.rows[0].cells, headers):
        cell.text = str(header)
    for values in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = str(value)
    return table


def create_docx_report(path, quality, cluster_selection, cluster_summary,
                       sentiment, evaluation, eda=None):
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = DocxInches(11)
    section.page_height = DocxInches(8.5)
    section.top_margin = DocxInches(0.55)
    section.bottom_margin = DocxInches(0.55)
    section.left_margin = DocxInches(0.6)
    section.right_margin = DocxInches(0.6)
    document.add_heading("Sistem de recomandare restaurante Yelp", 0)
    document.add_paragraph("Raport final al proiectului", style="Subtitle")
    document.add_heading("Rezumat executiv", level=1)
    document.add_paragraph(
        "Proiectul implementează un flux Spark pentru pregătirea datelor Yelp, EDA, "
        "clustering de restaurante, analiză de sentiment cu supraveghere slabă și "
        "patru metode de recomandare. Rezultatele și protocolul sunt prezentate mai jos."
    )

    document.add_heading("Calitatea datelor", level=1)
    add_docx_table(document,
        ["Set de date", "Rânduri", "Chei duplicate", "Chei lipsă", "Ratinguri invalide"],
        [[row["dataset"], row["row_count"], row["duplicate_id_count"],
          row["null_id_row_count"], row["invalid_rating_count"]]
         for row in quality]
    )

    document.add_heading("Metodologie", level=1)
    document.add_paragraph(
        "Perechile repetate utilizator–restaurant sunt agregate. Cea mai recentă "
        "interacțiune este ținută deoparte pentru utilizatorii cu cel puțin două restaurante "
        "distincte; restul interacțiunilor sunt folosite la antrenare. Relevanța în ranking "
        "înseamnă rating held-out de minimum patru stele, iar Precision@10, Recall@10 și "
        "NDCG@10 se calculează pe lista reală de recomandări a fiecărei metode."
    )
    document.add_paragraph(
        "Clasele de sentiment sunt etichete slabe: 1–2 stele negativ, 3 neutru și 4–5 pozitiv. "
        "ALS folosește ratinguri explicite și este evaluat numai unde ID-urile utilizatorilor "
        "și item-urilor sunt cunoscute în train. Baseline-ul de popularitate elimină din "
        "pool item-urile deja văzute de fiecare utilizator și recalculează rangurile."
    )
    document.add_paragraph(
        "Modelul content-based folosește categoriile restaurantelor pentru potrivirea tematică. "
        "Priorul item-ului este o medie Bayesiană calculată doar din ratingurile și numărul "
        "de interacțiuni din train; agregatele stars și review_count din catalog nu intră în ranking."
    )

    document.add_heading("Rezultate EDA", level=1)
    for finding in format_eda_findings(eda):
        document.add_paragraph(finding, style="List Bullet")

    best_cluster = max(cluster_selection, key=lambda row: float(row["silhouette"]))
    document.add_heading("Clustering restaurante", level=1)
    document.add_paragraph(
        f"Numărul de clustere ales este {best_cluster['k']}, cu silhouette "
        f"{display_number(best_cluster['silhouette'])}, selectat dintre valorile evaluate."
    )
    add_docx_table(document,
        ["Cluster", "Restaurante", "Media stelelor", "Media review-urilor"],
        [[row["cluster"], row["restaurants"],
          display_number(row["average_rating"], 2),
          display_number(row["average_reviews"], 1)]
         for row in cluster_summary]
    )

    sentiment_row = sentiment[0]
    document.add_heading("Analiza sentimentului", level=1)
    document.add_paragraph(
        f"Acuratețe: {display_number(sentiment_row['accuracy'])}; F1 ponderat: "
        f"{display_number(sentiment_row['weighted_f1'])}; rânduri train: "
        f"{sentiment_row['train_rows']}; rânduri test: {sentiment_row['test_rows']}. "
        "Metricile măsoară acordul cu etichetele slabe derivate din stele, nu cu adnotări umane independente."
    )

    document.add_heading("Compararea recomandatoarelor", level=1)
    add_docx_table(document,
        ["Metodă", "RMSE", "MAE", "Precision@10", "Recall@10", "NDCG@10", "Acoperire ALS"],
        [[row["model"], display_number(row["RMSE"]), display_number(row["MAE"]),
          display_number(row["Precision@10"], 6),
          display_number(row["Recall@10"], 6),
          display_number(row["NDCG@10"], 6),
          display_number(row["ALS_prediction_coverage"], 6)]
         for row in evaluation]
    )
    evaluation_by_name = {row["model"]: row for row in evaluation}
    best_ranked_model = max(
        evaluation,
        key=lambda row: float(row["NDCG@10"])
    )
    document.add_paragraph(
        f"Cel mai mare NDCG@10 observat este pentru {best_ranked_model['model']} "
        f"({float(best_ranked_model['NDCG@10']):.6f}). Valorile Content-based și Hybrid sunt "
        f"{float(evaluation_by_name['Content-based']['NDCG@10']):.6f}, respectiv "
        f"{float(evaluation_by_name['Hybrid']['NDCG@10']):.6f}; comparația este descriptivă "
        "și se bazează pe o singură separare temporală."
    )

    document.add_heading("Limitări", level=1)
    for limitation in [
        "Etichetele de sentiment sunt derivate din ratinguri și nu reprezintă adevăr independent.",
        "Protocolul de ranking ține deoparte o singură interacțiune recentă și evaluează o singură separare temporală.",
        "ALS nu poate prezice utilizatori sau restaurante held-out absente din indexul de antrenare.",
        "Ponderile hibridului sunt fixe, iar candidații content-based sunt limitați pe categorii.",
        "Check-in-urile și tips-urile Yelp nu sunt folosite; rularea locală completă consumă resurse."
    ]:
        document.add_paragraph(limitation, style="List Bullet")

    figure_files = [
        ("01_restaurant_rating_distribution.png", "Distribuția ratingurilor restaurantelor"),
        ("03_restaurant_categories.png", "Cele mai frecvente categorii"),
        ("05_restaurants_by_city.png", "Restaurante pe orașe"),
        ("07_user_activity_distribution.png", "Activitatea utilizatorilor"),
        ("14_review_text_length.png", "Lungimea textului review-urilor"),
        ("15_review_rating_distribution.png", "Distribuția ratingurilor review-urilor"),
        ("12_restaurant_clustering.png", "Clustere de restaurante")
    ]
    for file_name, caption in figure_files:
        figure_path = BASE_DIR / "data" / "figures" / file_name
        if figure_path.exists():
            document.add_heading(caption, level=2)
            document.add_picture(str(figure_path), width=DocxInches(6.2))

    for paragraph in document.paragraphs:
        for run in paragraph.runs:
            run.font.name = "Arial"
            if run.font.size is None:
                run.font.size = DocxPt(10)
    document.save(path)


def add_bullet_slide(presentation, title, bullets):
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = title
    text_frame = slide.placeholders[1].text_frame
    text_frame.clear()
    for index, bullet in enumerate(bullets):
        paragraph = text_frame.paragraphs[0] if index == 0 else text_frame.add_paragraph()
        paragraph.text = bullet
        paragraph.level = 0
        paragraph.font.size = Pt(21)
    return slide


def create_presentation(path, quality, cluster_selection, cluster_summary,
                        sentiment, evaluation, eda=None):
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)

    title_slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    title_slide.shapes.title.text = "Recomandări de restaurante Yelp"
    title_slide.placeholders[1].text = "Rezultate și evaluare"

    quality_by_name = {row["dataset"]: row for row in quality}
    data_bullets = [
        f"Restaurante: {quality_by_name.get('restaurants', {}).get('row_count', 'n/a')}",
        f"Review-uri: {quality_by_name.get('reviews', {}).get('row_count', 'n/a')}",
        f"Utilizatori: {quality_by_name.get('users', {}).get('row_count', 'n/a')}",
        "Textul review-ului este opțional pentru recomandare; sentimentul filtrează textele goale."
    ]
    add_bullet_slide(presentation, "Date și pregătire", data_bullets)

    add_bullet_slide(
        presentation,
        "Constatări EDA",
        format_eda_findings(eda)
    )

    add_bullet_slide(presentation, "Flux de lucru", [
        "Curățarea datelor Yelp despre business-uri, review-uri și utilizatori; profilarea calității.",
        "Cea mai recentă interacțiune per utilizator eligibil este ținută deoparte.",
        "EDA, clustering, sentiment cu etichete slabe și patru recomandatoare.",
        "Compararea listelor Top-10 reale cu etichete de relevanță held-out comune."
    ])

    best_cluster = max(cluster_selection, key=lambda row: float(row["silhouette"]))
    add_bullet_slide(presentation, "Clustere de restaurante", [
        f"k = {best_cluster['k']} ales prin silhouette pe un eșantion cu seed fix.",
        f"Silhouette pe eșantion = {display_number(best_cluster['silhouette'])}.",
        "Caracteristici: rating, logaritmul numărului de review-uri și numărul de categorii.",
        f"Clustere obținute: {len(cluster_summary)}."
    ])

    sentiment_row = sentiment[0]
    add_bullet_slide(presentation, "Analiza sentimentului", [
        f"Acuratețe: {display_number(sentiment_row['accuracy'])}.",
        f"F1 ponderat: {display_number(sentiment_row['weighted_f1'])}.",
        "Etichete: 1–2 negativ, 3 neutru, 4–5 pozitiv.",
        "Interpretare: acord cu etichetele slabe derivate din stele, nu cu adevărul independent despre sentiment."
    ])

    add_bullet_slide(presentation, "Protocolul de evaluare", [
        "Separare temporală per utilizator: ultima interacțiune; minimum două restaurante.",
        "Item relevant în held-out: rating ≥ 4 stele.",
        "Content-based folosește categorii și prioruri calculate exclusiv din train, nu agregatele stars/review_count din catalog.",
        "Popularitatea elimină item-urile deja văzute din pool-ul global înainte de Top-10.",
        "Metricile de ranking sunt mediate peste utilizatorii cu un item relevant held-out.",
        "RMSE/MAE ALS folosesc numai perechi utilizator/item cunoscute în train; se raportează acoperirea."
    ])

    table_slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    table_slide.shapes.title.text = "Compararea recomandatoarelor"
    headers = ["Metodă", "RMSE", "MAE", "P@10", "R@10", "NDCG@10", "Acop. ALS"]
    table = table_slide.shapes.add_table(
        len(evaluation) + 1, len(headers), Inches(0.35), Inches(1.5),
        Inches(12.6), Inches(0.65 * (len(evaluation) + 1))
    ).table
    for column, header in enumerate(headers):
        table.cell(0, column).text = header
    for row_index, row in enumerate(evaluation, start=1):
        values = [
            row["model"], display_number(row["RMSE"], 3),
            display_number(row["MAE"], 3),
            display_number(row["Precision@10"], 6),
            display_number(row["Recall@10"], 6),
            display_number(row["NDCG@10"], 6),
            display_number(row["ALS_prediction_coverage"], 6)
        ]
        for column, value in enumerate(values):
            table.cell(row_index, column).text = value
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(15)
                    run.font.color.rgb = RGBColor(31, 41, 55)

    best_model = max(evaluation, key=lambda row: float(row["NDCG@10"]))
    evaluation_by_name = {row["model"]: row for row in evaluation}
    add_bullet_slide(presentation, "Concluzii și limitări", [
        f"Cel mai bun NDCG@10 observat: {best_model['model']} ("
        f"{display_number(best_model['NDCG@10'])}).",
        "NDCG@10 Content-based / Hybrid: "
        f"{float(evaluation_by_name['Content-based']['NDCG@10']):.6f} / "
        f"{float(evaluation_by_name['Hybrid']['NDCG@10']):.6f}.",
        "O singură separare temporală oferă un rezultat descriptiv; alte separări pot schimba ranking-ul.",
        "Sentimentul folosește etichete slabe; ALS are limitări pentru cold-start.",
        "Ponderile hibridului sunt fixe; check-in-urile și tips-urile nu sunt integrate."
    ])

    presentation.save(path)


def main():
    missing = [path for path in REQUIRED_RESULTS if not path.is_file()]
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Cannot generate final documents; run the preceding pipeline "
            "stages first:\n" + missing_list
        )

    quality = read_csv_rows(REQUIRED_RESULTS[0])
    cluster_selection = read_csv_rows(REQUIRED_RESULTS[1])
    cluster_summary = read_csv_rows(REQUIRED_RESULTS[2])
    sentiment = read_csv_rows(REQUIRED_RESULTS[3])
    evaluation = read_csv_rows(REQUIRED_RESULTS[4])
    eda = read_eda_summary()
    if not quality or not cluster_selection or not cluster_summary or not sentiment:
        raise ValueError("One or more final result files are empty.")
    if len(evaluation) != 4:
        raise ValueError("Expected evaluation results for all four recommenders.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_content = build_report_content(
        quality, cluster_selection, cluster_summary, sentiment, evaluation, eda
    )
    (REPORTS_DIR / "final_report.md").write_text(
        report_content, encoding="utf-8"
    )
    create_docx_report(
        REPORTS_DIR / "final_report.docx",
        quality, cluster_selection, cluster_summary, sentiment, evaluation, eda
    )
    create_presentation(
        REPORTS_DIR / "final_presentation.pptx",
        quality, cluster_selection, cluster_summary, sentiment, evaluation, eda
    )
    print(f"Generated reports in {REPORTS_DIR}")


if __name__ == "__main__":
    main()