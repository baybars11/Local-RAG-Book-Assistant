#  Yerel RAG Kitap Öneri Asistanı (Local AI Book Recommender)

Bu proje, kullanıcının ruh haline veya aradığı temalara göre anlamsal arama (semantic search) yaparak kitap önerilerinde bulunan, **%100 yerel (offline) çalışan bir Yapay Zeka Destekli RAG (Retrieval-Augmented Generation)** uygulamasıdır. 

Dış bir API'ye veya internet bağlantısına ihtiyaç duymadan, yerel donanım üzerinde büyük dil modelleri (LLM) ve gömme (embedding) algoritmaları kullanılarak geliştirilmiştir.

##  Öne Çıkan Özellikler

*   **Tamamen Yerel Çalışma (Privacy-First):** Foundry Local SDK kullanılarak `qwen3-embedding-0.6b` ve `phi-3.5-mini` modelleri cihaz üzerinde koşturulmaktadır.
*   **Anlamsal Arama (Semantic Search):** Klasik kelime eşleştirmesi yerine, kullanıcının cümlelerindeki anlamı kavrayarak 1.000 adetlik temizlenmiş Türkçe kitap veri setinde vektörel arama yapar.
*   **Paralel Veri İşleme (Multithreading):** Binlerce kitabın vektör gömütlerinin (embeddings) çıkarılması sürecindeki I/O darboğazını aşmak için Python `concurrent.futures` kütüphanesiyle çoklu iş parçacığı mimarisi kurgulanmış ve işlem süresi minimize edilmiştir.
*   **Sıfır Halüsinasyon (Strict Prompting):** LLM'in uydurma (hallucination) eğilimini engellemek için benzerlik eşiği (cosine similarity threshold) ve katı sistem istemleri (system prompts) kullanılmıştır. Alakasız aramalarda sistem dürüstçe sonuç bulamadığını belirtir.
*   **Kullanıcı Dostu Arayüz:** Streamlit ile modern ve hızlı bir web arayüzü tasarlanmıştır.

##  Kullanılan Teknolojiler
*   **Dil:** Python 3.x
*   **Yapay Zeka SDK:** Foundry Local SDK
*   **Modeller:** Qwen3-Embedding-0.6B (Vektörleme), Phi-3.5-Mini (Yorumlama)
*   **Veritabanı:** SQLite (Vektör ve Metin Depolama)
*   **Veri Analizi:** Pandas, NumPy
*   **Arayüz:** Streamlit

##  Proje Mimarisi

*   `TurkishBookDataSet.csv` : Ham veri seti.
*   `prepare_data.py` : Veri temizleme (Data Cleaning) katmanı. Eksik ve kalitesiz verileri filtreleyerek SQL ilişkisel tablolarını oluşturur.
*   `update_embeddings.py` : Yüksek performanslı vektör çıkarma motoru. Çoklu iş parçacığı (multithreading) kullanarak metinleri vektörlere çevirir ve SQLite'a batch (yığın) olarak yazar.
*   `app.py` : Sistemin kullanıcı ile buluştuğu Streamlit web arayüzü ve RAG sorgu merkezi.
*   `books_rag.db` : Tüm temiz verilerin ve vektörlerin tutulduğu yerel veritabanı.

##  Kurulum ve Çalıştırma

**1. Veritabanını Hazırlama ve Temizleme**
Ham veriyi temizleyip SQL tablolarını oluşturmak için:
    ```bash
*    python prepare_data.py

** 2. Vektörleri Çıkarma (Multithreaded)
* Veritabanındaki kitapların matematiksel vektörlerini çıkarmak için

*   python update_embeddings.py

**3. Uygulamayı Başlatma  
* Sistemi tarayıcıda çalıştırmak için:

*   python -m streamlit run app.py