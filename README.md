# VieNeu-TTS v3 Turbo Enhanced VN Studio (Google Colab & Kaggle T4x2 GPU)

Ứng dụng Desktop tổng hợp giọng nói Tiếng Việt & tên riêng Tiếng Anh chuẩn tự nhiên (**48.000 Hz**), chạy trên GPU đám mây miễn phí (**Google Colab / Kaggle T4x2**) qua Cloudflare Tunnel.

## Điểm nổi bật phiên bản VieNeu-TTS v3 Turbo Enhanced
- **Engine**: `blaze-voice-ai/vienue-v3-turbo-enhanced` (hỗ trợ tự động fallback công khai sang `pnnbao-ump/VieNeu-TTS-v3-Turbo`).
- **Unified Batching & Whisper Batch Auto-QA**: Đồng bộ kích thước batch chuẩn **64** trên mọi GPU (Google Colab T4/P100/L4/A100 & Kaggle Dual-GPU T4 x2; **16** trên CPU) kèm OOM auto-halving, time-domain WSOLA giữ chất giọng trong trẻo, truyền tải lossless FLAC 48kHz và Whisper ASR batch (`batch_size=16`) kiểm duyệt tự động.
- **23+ Giọng Preset tích hợp sẵn** (Nam/Nữ · Bắc/Trung/Nam · Tin tức / Kể chuyện / Tự nhiên) dùng ngay không cần file mẫu.
- **Voice Cloning 48kHz**: Nhân bản giọng mới từ audio mẫu sạch 3–8 giây (.wav/.mp3), lưu profile `.pt` dùng được cả trên Linux Colab và Windows Desktop.
- **Tối ưu bản tin Bóng đá & Song ngữ Anh-Việt**: Bảo toàn nguyên bản tên CLB/cầu thủ quốc tế, tự động chuẩn hóa tỷ số (`1-0`, `1-1`), U17–U23, ngày tháng, Auto-QA 2 lớp (Silence Gate + Whisper ASR).

## Cấu trúc mã nguồn chính
- `vieneu_desktop.py`: Điểm khởi chạy ứng dụng Desktop GUI (`PySide6`).
- `vieneu_mcp.py`: Máy chủ MCP (Model Context Protocol) tích hợp AI Agent.
- `vieneu_studio/`: Gói mã nguồn chính (`gui/`, `models/`, `utils/`, `workers/`, `mcp/`).
- `colab/`: Script và Jupyter Notebook cho Google Colab GPU & Kaggle Dual-GPU T4x2.

## Khởi chạy nhanh
1. Cài thư viện Desktop: `pip install -r requirements.txt`
2. Chạy ứng dụng: `python vieneu_desktop.py` (hoặc double-click `run.bat`)
3. Copy Script Colab / Kaggle T4x2 hoặc mở notebook trong thư mục `colab/`, dán `HF_TOKEN` (sau khi bấm **Agree and access repository** trên Hugging Face) -> Run -> dán link `trycloudflare.com` vào app!
