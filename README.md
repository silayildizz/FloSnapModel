# 🥿 FloSnap – Ayakkabı Görsel Arama ve Öneri Sistemi

FloSnap, e-ticaret sitelerinden (FLO, Trendyol vb.) toplanan ayakkabı görsellerini ve ürün metadatasını kullanarak **görsel benzerlik araması** ve **öneri sistemi** sağlayan bir projedir.  
Kullanıcı bir ayakkabı görseli veya kısa bir metin verdiğinde, benzer ürünleri anında listeler.

---

## 🚀 Özellikler
- 🔎 **CLIP Tabanlı Embedding**: openai/clip-vit-base-patch32 modeli ile görsel ve metin özellik çıkarımı  
- 🗂 **Büyük Katalog Desteği**: 1-2K ürün, çoklu açı (ön, yan, arka, taban)  
- ⚡ **FAISS İndeksleme**: Yüksek hızlı benzerlik araması  
- 🖼 **Streamlit Arayüzü**: Web tabanlı demo arayüzü  
- 🤖 **Gelişmiş Filtreleme**: Marka, renk, cinsiyet, materyal gibi metadata filtreleri

---

## 📦 Teknolojiler
| Katman | Kullanılan Teknoloji |
|-------|----------------------|
| Veri Toplama | **Scrapy**, Requests |
| Görsel İşleme | **Python**, PIL |
| Model | **PyTorch**, Hugging Face Transformers (CLIP) |
| İndeksleme | **FAISS** |
| Arayüz | **Streamlit** |
| Veri Yönetimi | Pandas, JSON/CSV |

---

## ⚙️ Kurulum
### 1️⃣ Ortam Kurulumu
```bash
git clone https://github.com/<kullanici_adi>/FloSnapModel.git
cd FloSnapModel
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt

python make_embed.py         # Embedding çıkarımı
python build_index_clip.py    # FAISS indeks oluşturma
streamlit run app_son.py      # Web arayüzünü başlat

FloSnapModel/
├── data/                   # Katalog ve embedding dosyaları
├── dataset/images/          # İndirilen görseller
├── build_catalog.py         # Katalog oluşturma
├── build_index_clip.py      # FAISS indeksleme
├── make_embed.py            # Embedding çıkarımı
├── app_son.py               # Streamlit arayüzü
└── requirements.txt
