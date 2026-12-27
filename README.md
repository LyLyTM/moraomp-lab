# moraomp-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**One → Many → Photorealistic (OMP)**: nhân một demonstration robot
thành nhiều bố cục, verify quỹ đạo trong mô phỏng, rồi ghép với quan
sát render — lấy cảm hứng từ paper *MoRA-World: A World Robots Can
Practice In* (arXiv:2612.40964, nộp 24/12/2026,
https://arxiv.org/abs/2612.40964).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập simulator thần kinh lai, model video MiniMax H3,
> pretrain 5.000 giờ video, teleoperation VR 24 fps hay số liệu của
> tác giả (success robot thật trung bình 18% → 66% trên ba nhiệm vụ
> tabletop và hai nhiệm vụ mobile). Lab tự hình thức hoá câu hỏi cốt
> lõi của OMP ở quy mô nhỏ nhất: **khi nào nhân bản một demo thành
> nhiều bố cục rồi verify + render thật sự thắng demo gốc, và khi nào
> nhiễu render / bộ lọc verify / điểm mù của planner đảo ngược lợi
> ích đó?**

## Mô hình

- Bố cục đánh chỉ số theo độ lệch `s = 0, 1, 2, ...` so với bố cục
  demo. Chương trình nhiệm vụ (coding agent) lập quỹ đạo cho bố cục
  `s` đúng vật lý với xác suất `a(s) = (7/8)·(3/4)^s`.
- Một tập huấn luyện là danh sách ví dụ `(bố cục, số lượng, độ đúng)`
  — số lượng có thể là phân số (kỳ vọng sau lọc), độ đúng là xác
  suất ví dụ dạy đúng hành động. Policy train trên tập đó thành công
  ở bố cục test `t` với
  `P(t) = (w0·c0 + Σ count_s·(1/2)^|s−t|·correct_s) / (w0 + Σ count_s·(1/2)^|s−t|)`,
  trong đó `(w0, c0) = (1/2, 1/4)` là prior chưa train. Ba lực cùng
  tác động: thêm dữ liệu pha loãng prior, bố cục gần giúp nhiều hơn
  bố cục xa, ví dụ nhiễm độc kéo policy xuống.
- Năm chiến lược: **demo** (một ví dụ đúng ở bố cục 0), **clone**
  (một quỹ đạo chưa verify mỗi bố cục), **omp** (verify trong sim —
  phát hiện quỹ đạo sai với tỉ lệ `d = 3/4`, loại nhầm quỹ đạo đúng
  `f = 1/8` — rồi render quan sát, render lật hành động được dạy với
  xác suất `η = 1/8`), **omp_replan3** (tối đa 3 lần lập kế hoạch mỗi
  bố cục, dừng ở quỹ đạo verify đầu tiên, phản hồi cải thiện planner
  theo hình học trừ khi có điểm mù hệ thống), **oracle** (một ví dụ
  đúng mỗi bố cục, không nhiễu render). Test trên bố cục 0..4 đều
  nhau. Mọi thứ exact, không Monte-Carlo.

## Phát hiện chính (số exact từ `benchmarks/run.py`, 10 bảng, ~1 giây)

- **Nhân bản không verify thua demo gốc về trung bình, chỉ thắng ở
  bố cục khó nhất**: clone trung bình 0,4791 so demo 0,5217, nhưng
  worst-layout 0,3472 so 0,3333. "Many" một mình không phải dữ liệu
  tốt hơn — nó là dữ liệu *rộng hơn và bẩn hơn*, và độ bẩn thắng ở
  trung bình. Census 81 ô `(decay, d, f, η)`: clone thắng demo về
  trung bình chỉ 27/81 ô, về worst-layout 54/81 ô.
- **Verify + render đảo ngược kết quả, replan đảo ngược thêm một
  lần**: OMP 0,5859/0,4983, OMP+replan 0,6516/0,5966 (kỳ vọng 7,81
  lần lập kế hoạch cho 5 bố cục), oracle 0,8613/0,8462. Replan thắng
  OMP thường ở **81/81** ô census; OMP thắng clone 62/81 ô nhưng chỉ
  thắng demo 40/81 ô — đối thủ khó đánh bại nhất của OMP không phải
  clone bẩn mà là demo gốc sạch.
- **Nhiễu render có ngưỡng đảo ngược exact**: trung bình OMP tuyến
  tính theo `η`, cắt demo tại `η = 0,2789` và cắt clone tại
  `η = 0,3808`. Hai góc nhìn cộng dồn: head `η = 1/8` + wrist
  `η = 1/4` cho `η` chung 0,3438 — đã qua ngưỡng thua demo. Replan
  nới ngưỡng thua demo lên `η = 0,3693`. Ở `η = 1/2` mọi ví dụ dạy
  đúng với xác suất đúng 1/2 bất kể verify tốt thế nào: render là
  trần của toàn bộ pipeline.
- **Bộ lọc verify tạo thiên lệch chọn mẫu đúng chỗ cần dữ liệu
  nhất**: tỉ lệ giữ giảm 0,7969 → 0,4230 theo độ lệch, nên dataset
  OMP lệch về bố cục dễ (tỉ trọng 27,31% ở s=0 so 14,50% ở s=4, tổng
  giữ kỳ vọng chỉ 2,92/5 ví dụ), trong khi tỉ lệ "verify giả" trong
  phần được giữ tăng 3,92% → 42,74%. Cộng khoảng cách vật lý sim→thật
  1/8 và nhiễu render, xác suất quỹ đạo đã verify vẫn dạy sai hành
  động thật tăng 0,2445 → 0,4992: ở bố cục lệch nhất, "đã verify"
  gần như tung đồng xu. Replan sửa thiên lệch này gần như phẳng
  (tỉ trọng 20,74% → 19,19%, tổng 4,79/5) — giá trị lớn nhất của
  replan là *độ phủ*, không chỉ độ đúng.
- **"Many" có điểm dừng, và clone dừng rất sớm**: train trên bố cục
  0..N−1, test 0..4 — clone đạt đỉnh trung bình ở N=2 (0,5294) rồi
  giảm đều xuống 0,4537 ở N=9 vì bố cục xa nhiễm độc nhiều hơn độ
  phủ chúng thêm; OMP đỉnh ở N=5 (0,5859), replan đỉnh quanh N=5–6
  (0,6516) rồi phẳng/giảm nhẹ trong khi số lần lập kế hoạch tăng
  7,81 → 15,73. Nhân bản quá vùng test là tự làm bẩn dataset.
- **Ngân sách lập kế hoạch tối ưu bỏ rơi bố cục khó nhất**: phân bổ
  exact số lần thử (0–3/bố cục) dưới ngân sách B — với mọi B từ 3
  đến 11, phân bổ tối ưu cho bố cục s=4 **0 lần thử**, dồn vào bố
  cục giữa (B=8: `(1,2,2,3,0)` đạt 0,6300 so chia đều 0,6164); chỉ
  từ B=12 bố cục khó nhất mới được chạm tới. Tối ưu trung bình và
  công bằng với bố cục khó là hai mục tiêu khác nhau, và ngân sách
  nhỏ ép chọn cái đầu.
- **Điểm mù hệ thống giết replan**: nếu planner có điểm mù trên bố
  cục với xác suất `blind` (phản hồi không nâng được nó), trung bình
  replan giảm 0,6516 → 0,5822 ở `blind = 1/2` (đã thua OMP thường
  0,5859) → 0,4714 ở `blind = 1` (thua cả clone), trong khi số lần
  thử kỳ vọng *tăng* 7,81 → 9,64. Replan chỉ đáng khi thất bại mang
  thông tin; thất bại hệ thống biến nó thành cách đốt ngân sách đắt
  nhất trong các chiến lược.
- **Chất lượng bộ phát hiện verify quyết định dấu của OMP**: `d = 0`
  (verify vô dụng) OMP 0,4507 — tệ hơn clone vì vẫn trả nhiễu render;
  `d = 1/2` mới vượt demo (0,5288), `d = 1` đạt 0,6653. Loại nhầm
  `f = 1/2` kéo OMP xuống 0,4956, dưới demo: bộ lọc quá tay cũng
  phá như bộ lọc mù, qua đường mất độ phủ.
- **Bộ nhớ góc nhìn 3D và pretrain cross-embodiment là hai cách mua
  lại ngưỡng η**: quên chi tiết mỗi lần revisit 1/8 đẩy η từ 0,0625
  lên 0,5191 sau 5 lần quay lại (qua mọi ngưỡng đảo ngược); bộ nhớ
  mạnh gấp 4 giữ η ở 0,2001. Prior từ video pretrain bão hoà theo
  giờ và suy giảm theo khoảng cách embodiment: 5.000 giờ ở khoảng
  cách 0 nâng prior 0,2500 → 0,6667, ở khoảng cách 3 chỉ 0,4258 —
  giờ video của embodiment xa mua được ít hơn một nửa.
- **Closed-loop trên view render phân kỳ theo tuổi refresh**: 12
  bước không refresh thành công 0,1541; refresh mỗi 3 bước 0,6860,
  mỗi 2 bước 0,8266. DP refresh tối ưu: chi phí refresh 1/20 →
  refresh mỗi 2 bước, 1/10 → mỗi 3, 1/5 → tại bước 4 và 8. Và số
  bước khử nhiễu có điểm tối ưu nội tại: chất lượng render tăng theo
  k nhưng độ cũ của chunk tăng theo, hiệu quả đỉnh đúng ở k=4
  (0,7242, 24 fps theo hiệu chuẩn của lab) rồi giảm — khớp về cấu
  trúc với lựa chọn distill 4 bước của abstract, dù số liệu là của
  lab.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.run               # 10 bảng exact, ~1 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact rational (`Fraction`, stdlib-only) simulation of the
One → Many → Photorealistic idea from MoRA-World
(arXiv:2612.40964, abstract only — no reproduction of the system or
its 18% → 66% real-robot numbers). Layouts sit at shift `s` from one
demonstration; a task program plans correct trajectories with
probability `(7/8)(3/4)^s`; a policy's success is a kernel-weighted
average of training-example correctness against an untrained prior.
Findings: unverified cloning loses to the single clean demo on
average (0.4791 vs 0.5217) while winning the worst layout; sim
verification + rendering reverses this (0.5859), replanning after
failure reverses it further (0.6516, winning 81/81 census cells);
render noise has exact reversal thresholds (OMP falls below the demo
at η = 0.2789, below cloning at η = 0.3808, and head+wrist desync
combines past the demo threshold); verification filtering biases the
dataset toward easy layouts (27.31% vs 14.50% share, false-verified
share up to 42.74%) and replanning's main value is restoring
coverage; "Many" saturates early (clone peaks at 2 layouts, OMP at
5); the mean-optimal attempt budget abandons the hardest layout
entirely until B ≥ 12; a systematic planner blind spot makes
replanning worse than cloning while costing more attempts;
closed-loop success on rendered views collapses without refresh
(0.1541 over 12 steps vs 0.8266 refreshing every 2), and denoising
steps have an interior optimum at k = 4 under a staleness penalty.

## Giấy phép

MIT — xem `LICENSE`.
