# LAB 21 · Báo cáo (1 trang)

Nhóm: Cá nhân — Nguyễn Đình Nam (`2A202603797`) · Lớp: L3B · Máy: Colab T4 GPU (15360 MiB) · Adapter: live do nhóm train
Đường: LogiX · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-NguyenDinhNam-2A202603797-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1TylmE0JQMV_J9AEassdaeUtsiQ6ppzLe?usp=share_link · Công cụ AI đã dùng: Antigravity (hỗ trợ kiểm tra môi trường, đọc code và tổng hợp báo cáo từ `results/`)

## 1 · Mask audit
Ở mode `decision`, chỉ phần quyết định cuối của model (`<tool_call>…</tool_call><|im_end|>`, 37/1194 token = 3.1% ở mẫu `A-0002` decision 3/4) được tính loss. Toàn bộ system prompt, câu hỏi người dùng, các lượt trước, `<tool_response>` từ môi trường và phần `<think>` rỗng đều bị gán nhãn `-100` để không tính loss, tránh dạy model tự bịa kết quả tool. Prompt lúc inference khớp hoàn toàn làm prefix của chuỗi training (`True`).

## 2 · Train
Config: `r=16`, `α=32`, `target_modules=all-linear` (10,092,544 / 606,142,464 tham số = 1.67%), `lr=2e-4`, `epochs=1.0`, `fp16` · rows: 1040 (từ 1058 trajectory → 782 sau lọc verdict → 727 sau khử trùng; tách theo `task_id` không rò rỉ dev) · thời gian: 11.2 phút (`train_loss = 0.05782`).
Loss giảm xuống 0.05782 cho thấy adapter khớp tốt với phân bố token hành động trên tập train, nhưng không dùng loss để kết luận chất lượng vì loss thấp không đảm bảo model gọi đúng chuỗi tool end-to-end trên database thật ở tập dev.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3, 60 dev tasks mỗi contract)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.27 (`0.2667`) | 13283 |
| adapted | zero | 0.98 (`0.9833`) | 3409 |
| regression: contract còn lại (`sql`) | base `few` → adapted `few` | 0.17 (`0.1667`) → 0.12 (`0.1167`) | 1816 → 1908 |

Kết luận: LoRA SFT thắng áp đảo prompt tốt nhất của chính model base trên contract `tool` (`pass^k` tăng từ `0.27` lên `0.98`, `pass^1` từ `0.30` lên `0.99`), đồng thời giảm ~3.9 lần lượng token tiêu tốn cho mỗi task giải được (`13283` → `3409` tokens/solved) do không cần 4 ví dụ few-shot trong prompt. Đổi lại, có hiện tượng regression nhẹ ở contract `sql` không được train (`pass^k` giảm `-0.05`, từ `0.17` xuống `0.12`, dù tỉ lệ đúng format tăng từ `0.68` lên `0.85`).

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF, 30 dev tasks) | — | 0.9667 (`pass^1 = 0.9889`) |
| `n21-f16.gguf` | 1198.2 | 0.9667 (`pass^1 = 0.9889`) |
| `n21-Q8_0.gguf` | 639.4 | 0.9667 (`pass^1 = 0.9889`) |
| `n21-Q4_K_M.gguf` | 396.7 | 0.8667 (`pass^1 = 0.9333`) |

Export sang GGUF `f16` và lượng tử hóa `Q8_0` giữ nguyên hoàn toàn độ chính xác (`pass^k = 0.9667`), trong khi `Q4_K_M` giảm dung lượng xuống còn 396.7 MB nhưng mất `0.10` điểm `pass^k` (`0.8667`) do sai số lượng tử hóa 4-bit. Chat template được nhúng trực tiếp trong file GGUF (`template_in_gguf: true`, `template_kwargs_sent: true`), và cả 3 file đều chạy trên cùng 30 task IDs (`same_task_ids: true`).

## 5 · Điều chúng tôi chưa chắc
Phép đo chỉ thực hiện trên 1 seed train (`seed=21`), với `k=3` lượt ở `temperature=0.7` trên tập dev 60 task cho bước 3 và lát cắt 30 task (`--limit 30`) cho bước 4; chưa chạy many-shot (`--many`) cho base do giới hạn VRAM của T4 (bước 3 phải dùng `--batch 4` để tránh OOM). Ngoài ra chưa thử nghiệm thêm nhánh `--no-template-kwargs` hay sweep hyperparameter (`r`, `lr`).
