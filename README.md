# RAG Assistant

PDF dokümanlarını indeksleyip, sorularını kaynak parçalarıyla birlikte yanıtlayan basit bir RAG (Retrieval-Augmented Generation) uygulaması.

## Özellikler

- PDF yükleme (sayfa numarasıyla chunk'lama: 1000 karakter, 200 overlap)
- ChromaDB ile kalıcı vektör deposu (cosine mesafesi)
- OpenAI uyumlu API üzerinden embedding (`qwen3-embedding-8b`) ve cevap üretimi (`qwen3.8-flash-next`)
- FastAPI arayüzü: REST endpointleri + gömülü web sayfası
- Cevapla birlikte kaynak parçalar gösterilir (dosya, sayfa, benzerlik skoru, metin)

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # LLM_API_KEY değerini doldur
```

`.env` değişkenleri:

| Değişken | Açıklama |
|---|---|
| `LLM_API_BASE` | OpenAI uyumlu API adresi (varsayılan: `https://evren-llmapi.ssyz.org.tr/v1`) |
| `LLM_API_KEY` | API anahtarın |
| `LLM_MODEL` | Cevap üreten model (varsayılan: `qwen3.8-flash-next`) |
| `EMBED_MODEL` | Embedding modeli (varsayılan: `qwen3-embedding-8b`) |

## Çalıştırma

```bash
uvicorn app.main:app --reload
```

Tarayıcıda `http://localhost:8000` adresini aç: PDF yükle, dokümanları gör, soru sor.

## API

| Method | Yol | Açıklama |
|---|---|---|
| `POST` | `/upload` | `multipart/form-data`, `file` alanıyla PDF gönderir; chunk'layıp indeksler |
| `GET` | `/documents` | Yüklü dokümanları listeler (dosya, sayfa, chunk sayısı) |
| `DELETE` | `/documents/{source}` | Dokümanı indeksten siler |
| `POST` | `/ask` | `{"question": "...", "k": 5}` → `{"answer": "...", "sources": [...]}` |
| `GET` | `/health` | Sağlık kontrolü |

Örnek:

```bash
curl -F "file=@belge.pdf" http://localhost:8000/upload
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "Belgede ne anlatılıyor?"}'
```

## Notlar

- Vektörler `chroma_db/` klasöründe saklanır (git'e girmez). Aynı isimde dosya tekrar yüklenirse eskisinin yerine geçer.
- Cevaplar kaynakları `[1]`, `[2]` şeklinde numaralı parçalarla atıflar; görsel arayüzde kaynak kartları cevap altında listelenir.
- Taranmış (görsel) PDF'lerden metin çıkarılamaz; böyle bir dosya yüklenince uyarı döner.
