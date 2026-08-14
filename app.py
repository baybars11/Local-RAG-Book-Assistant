# -*- coding: utf-8 -*-
import sqlite3
import json
import pandas as pd
import numpy as np
import streamlit as st
import foundry_local_sdk as foundry_local

#gerekli kütüphaneler yükleniyor

st.set_page_config(page_title="Yerel RAG Kitap Öneri Asistanı", page_icon="📚", layout="centered")

#streamlit cache mekanizması ile modellerin yüklenmesi optimize ediliyor
@st.cache_resource(show_spinner="Yapay Zeka Modelleri Hazırlanıyor, lütfen bekleyin...")
def load_models_safely():
    config = foundry_local.Configuration(app_name="rag_kitap_asistani")
    manager = foundry_local.FoundryLocalManager(config)
    
    e_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    e_model.download()
    e_model.load()
    
    c_model = manager.catalog.get_model("phi-3.5-mini")
    c_model.download()
    c_model.load()
    
    return e_model, c_model

#model güvenli bir şekilde çalıştırılıyor, hata durumunda çökmesini önlemek için try-except bloğu kullanılıyor
try:
    embedding_model, chat_model = load_models_safely()
except Exception as e:
    embedding_model, chat_model = None, None
    st.sidebar.error(f"⚠️ Model Hatası: {e}")

st.title("📚 Yapay Zeka Destekli Kitap Öneri Asistanı")
st.write("Aradığın konuyu veya nasıl bir hikaye okumak istediğini serbestçe yaz, yapay zeka veritabanımızdan sana en uygun kitabı önersin!")

#kosinüs benzerliği hesaplamak için bir fonksiyon tanımlanıyor
def cosine_similarity(vec1, vec2):
    vec1, vec2 = np.array(vec1), np.array(vec2)
    norm_a, norm_b = np.linalg.norm(vec1), np.linalg.norm(vec2)
    if norm_a == 0.0 or norm_b == 0.0: return 0.0
    return np.dot(vec1, vec2) / (norm_a * norm_b)

#kategorileri almak için bir fonksiyon tanımlanıyor
def get_categories():
    try:
        conn = sqlite3.connect("books_rag.db")
        cursor = conn.cursor()
        cursor.execute("SELECT CategoryName FROM Categories")
        cats = [row[0] for row in cursor.fetchall()]
        conn.close()
        return cats
    except:
        return []

#kullanıcının girdiği metni alır ve veritabanındaki kitap özetleri ile karşılaştırarak en uygun kitapları döndürür
def search_books_rag(query, selected_category):
    #kullanıcnın girdiği metni embedding modeline göndererek vektör haline getiriyoruz
    if embedding_model is None: return pd.DataFrame()
    conn = sqlite3.connect("books_rag.db")
    
    try:
        embed_client = embedding_model.get_embedding_client()
        query_vector = embed_client.generate_embedding(query).data[0].embedding
    except:
        conn.close()
        return pd.DataFrame()

    #sql sorgusu ile veritabanından kitap özetlerini çekiyoruz, seçilen kategoriye göre filtreleme yapıyoruz
    if selected_category == "Tumu":
        sql = "SELECT Title, Author, Summary, BookType, Embedding FROM Books WHERE Embedding IS NOT NULL"
        df = pd.read_sql_query(sql, conn)
    else:
        sql = "SELECT Title, Author, Summary, BookType, Embedding FROM Books WHERE BookType = ? AND Embedding IS NOT NULL"
        df = pd.read_sql_query(sql, conn, params=(selected_category,))
    conn.close()
    
    if df.empty: return df

    similarities = []
    for _, row in df.iterrows():
        try:
            similarities.append(cosine_similarity(query_vector, json.loads(row['Embedding'])))
        except:
            similarities.append(0.0)
            
    df['SimilarityScore'] = similarities
    df_filtered = df[df['SimilarityScore'] >= 0.50]       #threshold değeri 0.50 olarak ayarlandı, bu sayede daha alakalı sonuçlar döndürülüyor
    return df_filtered.sort_values(by='SimilarityScore', ascending=False).head(3)


#veritabanından çekilen en iyi kitabı kullanıcıya sunmak için bir fonksiyon tanımlanıyor
def generate_ai_comment(user_request, book_title, book_summary):
    if chat_model is None: return "Asistan şu an bağlı değil."
    
    # modele emir veriyoruz nasıl çalışması gerektiğini belirtiyoruz, kullanıcıyı yanıltmamak için uydurma yapmamasını söylüyoruz
    system_prompt = (
        "Sen son derece dikkatli, seçici ve dürüst bir edebiyat asistanısın. Sadece sana verilen kitap özetini baz al. "
        "Kullanıcının aradığı konu ile kitabın özeti GERÇEKTEN BİREBİR uyuşuyorsa, neden okuması gerektiğini tek cümleyle açıkla. "
        "Eğer kitap kullanıcının aradığı temaları tam olarak içermiyorsa, kullanıcıyı yanıltmamak adına KESİNLİKLE uydurma yapma "
        "ve SADECE 'Bu kitap aramanıza tam uymasa da kütüphanemizdeki en yakın sonuçtur.' yaz."
    )
    user_prompt = f"Kullanıcı isteği: '{user_request}'\nÖnerilen Kitap: '{book_title}'\nKitap Özeti: '{book_summary}'"
    
    try:
        chat_client = chat_model.get_chat_client() 
        return chat_client.complete_chat(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.1 # Yaratıcılığı kısıp analitikliği artırıyoruz
        ).choices[0].message.content
    except:
        return "Kütüphanemde aradığınız konuya tam uyan bir kitap yok, ancak matematiksel olarak en yakın sonuç bu."

cat_list = get_categories()
categories = ["Tumu"] + cat_list if cat_list else ["Tumu"]
selected_cat = st.selectbox("📖 Bir Kategori Seç (İsteğe Bağlı):", categories)

#  örnek placeholder metni 
user_query = st.text_input("🔍 Nasıl bir kitap arıyorsun?", placeholder="Örn: İçinde aşk, mutluluk ve hafif bir özlem barındıran şiirsel bir hikaye...")

if st.button("Kitap Önerisini Getir"):
    if not user_query:
        st.warning("Lütfen bir arama cümlesi yazın!")
    else:
        # kullanıcıya kütüphanenin tarandığını belirten bir spinner gösteriliyor
        with st.spinner("Kütüphane taranıyor..."):
            results = search_books_rag(user_query, selected_cat)

            #kullanıcıya sonuçları gösteriyoruz, eğer sonuç yoksa uyarı veriyoruz
            if results.empty:
                st.error("❌ Kütüphanemde aradığınız konuya uygun bir kitap bulamadım. Lütfen farklı bir tür veya konu aratın.")
            else:
                st.success("Senin için seçebildiğim en iyi kitaplar bulundu:")
                best_book = results.iloc[0]
                
                st.markdown("---")
                st.subheader(f"📖 {best_book['Title']}")
                st.write(f"**Yazar:** {best_book['Author']} | **Tür:** {best_book['BookType']}")
                
                with st.spinner("Yorum hazırlanıyor..."):
                    ai_comment = generate_ai_comment(user_query, best_book['Title'], best_book['Summary'])
                
                st.info(f"💡 **Asistanın Yorumu:** {ai_comment}")
                with st.expander("Kitabın Orijinal Özeti (Detaylar)"):
                    st.write(f"> {best_book['Summary']}")
                
                if len(results) > 1:
                    st.markdown("---")
                    st.write("📚 **Alternatif Öneriler:**")
                    for _, row in results.iloc[1:].iterrows():
                        st.write(f"- **{row['Title']}** ({row['Author']}) - *Benzerlik: %{round(row['SimilarityScore'] * 100)}*")