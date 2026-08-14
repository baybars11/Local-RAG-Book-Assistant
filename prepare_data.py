# -*- coding: utf-8 -*-
import sqlite3
import pandas as pd

print("Ana veri seti okunuyor...")
df = pd.read_csv("TurkishBookDataSet.csv")

# 1. Veri temizleme ve düzeltme
df["book_type"] = df["book_type"].replace({"Posliiye": "Polisiye"})
df = df.dropna(subset=["explanation", "name", "author", "book_type"])

df = df[df["explanation"].str.strip() != df["name"].str.strip()]
df = df[df["explanation"].str.len() > 50]

print(f"Temizleme sonrası toplam uygun kitap sayısı: {len(df)}")

# 2. Veri Setini 1000'e Düşürme (Rastgele Seçim)
# random_state=42 diyerek her çalıştırdığında aynı kaliteli 1000 kitabın seçilmesini garanti ediyoruz.
df_1000 = df.sample(n=1000, random_state=42).copy()
print(f"Veri seti başarıyla {len(df_1000)} kitaba düşürüldü!")

# 3. SQLite veritabanına bağlan
conn = sqlite3.connect("books_rag.db")
cursor = conn.cursor()

# 4. SQL Tablolarını oluştur
cursor.execute("""
CREATE TABLE IF NOT EXISTS Categories (
    CategoryID INTEGER PRIMARY KEY AUTOINCREMENT,
    CategoryName TEXT UNIQUE NOT NULL
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS Books (
    BookID INTEGER PRIMARY KEY AUTOINCREMENT,
    CategoryID INTEGER,
    Title TEXT NOT NULL,
    Author TEXT,
    Summary TEXT,
    BookType TEXT,
    Embedding TEXT,
    FOREIGN KEY (CategoryID) REFERENCES Categories (CategoryID)
)
""")
conn.commit()

# 5. 1000 Kitabı Veritabanına Aktarım
print("1000 kitap SQLite veritabanına aktarılıyor, lütfen bekle...")
for index, row in df_1000.iterrows():
    cat_name = row["book_type"]

    # Kategori ekle veya var olanın ID'sini al
    cursor.execute("INSERT OR IGNORE INTO Categories (CategoryName) VALUES (?)", (cat_name,))
    cursor.execute("SELECT CategoryID FROM Categories WHERE CategoryName = ?", (cat_name,))
    cat_id = cursor.fetchone()[0]

    # Kitabı ekle
    cursor.execute(
        """
        INSERT INTO Books (CategoryID, Title, Author, Summary, BookType)
        VALUES (?, ?, ?, ?, ?)
        """,
        (cat_id, row["name"], row["author"], row["explanation"], row["book_type"])
    )

conn.commit()
conn.close()

print("Başarılı! Yeni 'books_rag.db' oluşturuldu ve 1000 kitap veritabanına kaydedildi.")