# -*- coding: utf-8 -*-
import sqlite3
import json
import foundry_local_sdk as foundry_local
from concurrent.futures import ThreadPoolExecutor, as_completed

def load_embedding_model():
    print("Vektör modeli hazırlanıyor...")
    config = foundry_local.Configuration(app_name="rag_kitap_asistani")
    manager = foundry_local.FoundryLocalManager(config)
    
    e_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    e_model.download() 
    e_model.load()
    return e_model

def create_embeddings_parallel():
    embedding_model = load_embedding_model()
    # Modeli thread'lerin ortak kullanabilmesi için istemciyi baştan alıyoruz
    embed_client = embedding_model.get_embedding_client()
    
    conn = sqlite3.connect("books_rag.db", check_same_thread=False)
    cursor = conn.cursor()

    try:
        cursor.execute("ALTER TABLE Books ADD COLUMN Embedding TEXT")
    except sqlite3.OperationalError:
        pass

    cursor.execute("SELECT BookID, Summary FROM Books WHERE Embedding IS NULL")
    books = cursor.fetchall()

    if not books:
        print("Tüm kitapların vektörleri zaten çıkarılmış!")
        conn.close()
        return

    print(f"\nToplam {len(books)} kitap için PARALEL vektör çıkarımı başlıyor...")
    
    # Her bir thread'in çalıştıracağı çekirdek fonksiyon
    def get_embedding(book_id, summary):
        try:
            response = embed_client.generate_embedding(summary)
            vector_data = response.data[0].embedding 
            vector_json = json.dumps(vector_data)
            return book_id, vector_json
        except Exception as e:
            return book_id, None

    # İş parçacığı sayısı: İşlemcinin fiziksel/sanal çekirdek sayısına göre ayarlayabilirsin.
    # 8 veya 16 genelde iyi bir başlangıçtır.
    MAX_THREADS = 16 
    islenen = 0

    # Thread havuzunu başlat
    with ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        # Tüm görevleri havuza gönder
        future_to_book = {executor.submit(get_embedding, b_id, summary): b_id for b_id, summary in books}
        
        # Görevler tamamlandıkça (as_completed) sonuçları topla
        for future in as_completed(future_to_book):
            book_id, vector_json = future.result()
            islenen += 1
            
            if vector_json:
                cursor.execute("UPDATE Books SET Embedding = ? WHERE BookID = ?", (vector_json, book_id))
            
            # Veritabanını yormamak için her 100 kitapta bir toplu kayıt (batch commit) yapıyoruz
            if islenen % 100 == 0:
                print(f"İlerleme: [{islenen}/{len(books)}] kitap başarıyla vektörize edildi.")
                conn.commit()

    # Kalan son küsuratları da kaydet
    conn.commit()
    conn.close()
    print("\nHarika! Tüm kitapların vektör gömütleri veritabanına işlendi.")

if __name__ == "__main__":
    create_embeddings_parallel()