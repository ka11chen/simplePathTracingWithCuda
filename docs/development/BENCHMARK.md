# Benchmark 設定與決定（CPU baseline）

這份文件記錄三件事：
- 我們怎麼量測 speedup
- 用什麼設定
- 為什麼這樣決定

之後的 C++ 重構和 GPU 版本都要照這份設定量測，數字才能互相比較。

**目前的 CPU baseline：2.0**

| 項目 | 內容 |
| --- | --- |
| commit | `d253f01`（分支 `CPUbaseline-fix`） |
| 程式碼 | main `96fd52e`（含 SSS 多邊形 bug 修正）、`scenes/` 的 5 個場景、拿掉 `-flto` |
| tag | 待定（建議 `CPU_baseline_2.0`） |
| 結果 | 第 2 節，原始資料在 `benchResults/20261201-034837_d253f01_spp256/` |

---

## 1. 決定摘要

| 用途 | 設定 | 說明 |
|---|---|---|
| **日常量測** | **256 spp** | 量時間和 speedup。CPU、GPU 一律用同一個 spp |
| **量測場景** | **`scenes/` 的 5 個場景** | `01`、`diffuse`、`example`、`geometry`、`scattering`，每個場景各自算 speedup |
| **畫質標準（參考圖）** | **8192 spp** | 兩張 4096 spp（種子 999、1000）平均，用來判斷一張圖算得對不對。在 `references/`（第 5 節） |
| **最終驗證與展示** | **8192 spp** | 專案最後量一次 speedup，並輸出報告用的圖 |

固定不變的工作量設定：

| 項目 | 值 |
|---|---|
| 解析度 | 場景檔指定：`01` 是 600 × 400，其他都是 720 × 480 |
| 每條路徑最多 bounce 數 | `maxDepth = 32`（原本的設定） |
| 俄羅斯輪盤 | 照原樣（第 5 次 bounce 起，非鏡面 bounce） |
| 量測用種子 | 42 |
| 精度 | CPU 用 `double`（`-DDOUBLE_AS_REAL`）。GPU 預設用 `float`，報告裡要寫明 |

### 版本紀錄

| 版本 | commit | 內容 | 狀態 |
| --- | --- | --- | --- |
| 2.0 | `d253f01` | 修正 SSS 多邊形 bug、5 個場景、256 spp、沒有 `-flto` | **目前使用** |
| 1.0 | `d68313b`（tag `CPU_baseline_1.0`） | 只有 example，64 spp，`-flto` | **不要再用**。有 SSS 多邊形 bug：有 SSS 材質的多邊形網格，比正確結果暗 1.14–2.15 倍（見 `CPU_SSS_POLYGON_BUG.md`） |

---

## 2. CPU baseline 2.0 結果

256 spp，種子 42，GB10（10 × Cortex-X925 3.9 GHz + 10 × Cortex-A725 2.8 GHz）。

| 場景 | 20 執行緒（中位數，5 次） | 20 執行緒範圍 | 1 執行緒（1 次，固定大核） | 20 執行緒 ÷ 1 執行緒 |
|---|---|---|---|---|
| 01 | **4.33 s** | 4.30–4.35 s | **61.6 s** | 14.2 倍 |
| diffuse | **5.65 s** | 5.62–5.67 s | **81.3 s** | 14.4 倍 |
| example | **38.70 s** | 38.01–38.79 s | **535.4 s** | 13.8 倍 |
| geometry | **161.96 s** | 160.40–162.74 s | **2107.2 s** | 13.0 倍 |
| scattering | **20.95 s** | 20.47–21.08 s | **283.5 s** | 13.5 倍 |

- **量測時機器很安靜：** 每次執行前，用 `/proc/stat` 量 1 秒其他程式的 CPU 使用率，全部是 0–1%。
- **20 執行緒很穩定：** 每個場景 5 次的差距都在 3% 以內。
- **1 執行緒只跑 1 次：** 舊的掃描量到 1 執行緒的 CV 只有約 0.1%，所以一次就夠（第 4 節）。
- **結果不受執行緒數影響：** 5 個場景的 1 執行緒和 20 執行緒輸出逐位元相同。
- **20 執行緒的上限不是 20 倍：** 一半核心是 2.8 GHz 的小核，量到 13–14 倍是合理的。
- **跟舊量測一致：** 舊量測是 64 spp 的 example，1 執行緒 133.7 s、20 執行緒 9.38 s。乘以 4 是 535 s 和 37.5 s，跟這次吻合。

編譯與環境（`info.txt`）：

| 項目 | 值 |
| --- | --- |
| 編譯器 | gcc 13.3.0（Ubuntu 24.04） |
| 編譯參數 | `-O2 -pthread -g -DDOUBLE_AS_REAL -Wall -DNO_SDL`（沒有 `-flto`） |
| 執行檔 | `bin/pathTracing`，sha256 開頭 `6996e16382d58981` |
| 量測時間 | 2026-12-01 03:48–05:08 UTC，約 80 分鐘 |

### 為什麼拿掉 `-flto`

- **跟 GPU 的編譯條件一致：** GPU 版用 nvcc 連結，沒有 LTO。
- **輸出等價：** example 在 256 spp 下，有沒有 `-flto` 的輸出只差浮點捨入。93.6% 的像素逐位元相同，relMAE 小於 1e-4，各物體區域的亮度比都是 1.000。

  差異的原因：gcc 在 aarch64 預設 `-ffp-contract=fast`，會把乘法和加法合併成 FMA。LTO 改變了函式內嵌的位置，合併的地方也跟著不同。
- **速度不變：** example，20 執行緒，37.97 s 對 38.26 s。

---

## 3. 原版程式為什麼不能直接量

原版 `renderToWindow` 會**無限累積取樣**，直到關掉視窗才停止：

- **沒有終止條件：** 每個像素的取樣數沒有上限，而且各像素不一樣（慢的區塊取樣較少）。
- **不可重現：** 亂數種子包含 `time(NULL)`，每次執行結果都不同。

所以加了一個 `--bench` 模式：

- 每個像素剛好算 `spp` 個取樣，算完就結束。
- 種子固定。
- 只計時渲染本身（不含場景建立、讀檔、存檔）。

### 終止條件

一次 benchmark 由兩層條件決定何時結束：

1. **每條路徑（原本就有，沒改）：** 遇到下列任一情況就結束：
   - 什麼都沒打到
   - 打到光源
   - 能量趨近 0
   - 被俄羅斯輪盤終止
   - 達到 `maxDepth = 32`
2. **整張圖（新增）：** 每個像素剛好 `spp` 個取樣。所有列都算完、所有執行緒結束，計時才停止。

**種子**決定用哪些亂數，也就決定了路徑長短和實際工作量。固定種子，每次執行的工作量就完全相同。

### 結果不受執行緒數影響

- **原版：** 每個**執行緒**一個亂數產生器，執行緒動態領取 block。哪個像素拿到哪些亂數，取決於執行時的排程。
- **新版：** 每**一列像素**一個亂數產生器，種子由列號決定（`seed + 7919 × row + 19650218`）。每列只由一個執行緒處理，依序計算。

`benchBaseline.sh` 每次都會檢查 1 執行緒和 N 執行緒的輸出是否逐位元相同。

---

## 4. 為什麼日常用 256 spp

一開始選 64 spp，當時決定「GPU 版本出來後，如果 GPU 跑 64 spp 不到約 1 秒，就調到 128 或 256 spp」。

GPU 版本（GPUbaseline，float）跑 example 64 spp 約 0.33 s，已經觸發這個條件，所以改成 256 spp：

- **GPU 計時更準：** 照 64 spp 推估，GPU 在 256 spp 約 1.3 s（example）。啟動、首次載入 kernel 這些固定成本占的比例比較小。
- **CPU 成本可以接受：** 20 執行緒最慢的場景（geometry）約 2.7 分鐘。全部 5 個場景量一輪約 80 分鐘，其中 1 執行緒占大部分。
- **speedup 不受 spp 影響：** 下表是舊的 spp 掃描（example，`-flto`，修正 SSS bug 之前）。speedup 在 4 spp 以上就穩定，計時的 CV 都小於 1.3%。

| spp | 1 執行緒（中位數） | 20 執行緒（中位數） | 20 執行緒 ÷ 1 執行緒 |
|---|---|---|---|
| 1 | 2.21 s | 0.156 s | 14.18 |
| 4 | 8.65 s | 0.603 s | 14.36 |
| 16 | 33.9 s | 2.36 s | 14.35 |
| 32 | 67.3 s | 4.70 s | 14.34 |
| 64 | 133.7 s | 9.38 s | 14.25 |
| 128 | 265.7 s | 18.9 s | 14.07 |

---

## 5. 參考圖與正確性檢查

### 參考圖（baseline 2.0）

位置 `references/`，**有加進 git**（10 個 `.xyz` 共約 75 MB）。用 baseline 2.0 的執行檔（sha256 開頭 `6996e16382d58981`）、20 執行緒，在 2026-12-01 產生，約 2 小時。

| 檔案 | 內容 |
| --- | --- |
| `<場景>_s999.xyz`、`<場景>_s1000.xyz` | 4096 spp，種子 999 和 1000。8192 spp 參考圖就是兩張的平均，沒有另外存檔 |
| `info.txt` | 產生時的 commit、執行檔 checksum、設定 |
| `runs.txt` | 每張的 `BENCH` 行（耗時） |
| `sha256.txt` | 每張 `.xyz` 的 checksum。用同樣的程式重跑，應該逐位元相同 |
| `makeRefs.sh` | 產生這些圖的腳本（跟根目錄的 `makeRefs.sh` 相同） |

8-bit 的 `<場景>_s*.txt` 沒有加進 git（`.gitignore`），需要看圖時用 `--out` 重跑，或從 `.xyz` 轉。

品質檢查（Y 通道）：

| 場景 | 兩個種子的亮度比 | 參考圖本身的雜訊（relMAE） | 30×30 區塊差距的 95% 分位數 | 256 spp（種子 42）對參考圖的 relMAE | 雜訊占 256 spp 誤差的比例 |
| --- | --- | --- | --- | --- | --- |
| 01 | 0.9997 | 0.057 | 1.4% | 0.314 | 18% |
| diffuse | 0.9999 | 0.021 | 0.6% | 0.116 | 18% |
| example | 1.0010 | 0.063 | 1.8% | 0.317 | 20% |
| geometry | 1.0000 | 0.036 | 1.0% | 0.203 | 18% |
| scattering | 0.9999 | 0.059 | 2.1% | 0.310 | 19% |

- **參考圖本身的雜訊**＝ 平均（|種子 999 − 種子 1000| ÷ 2）÷ 參考圖平均亮度，也就是兩張平均之後剩下的雜訊。
- **256 spp 對參考圖的 relMAE**：GPU 跑 256 spp，每個場景的 relMAE 應該接近這一欄。明顯更大就要查。
- 雜訊都在 256 spp 誤差的 30% 以下，所以參考圖可以用來檢查 256 spp 的圖。
- 所有圖都沒有 NaN 或 Inf。

### 舊的參考圖不能再用

`sppSweep/ref.xyz` 和 `ref2.xyz` 是 2026-11-18 用有 SSS 多邊形 bug 的 CPU 產生的，而且只有 example 一個場景。跟新參考圖比，aerogel 立方體那一區暗了 12%（舊 ÷ 新 = 0.878）。其他物體都在 0.5% 以內，只有玻璃立方體 1.018，原因是舊參考圖自己的兩張在這一區就差了 2.7%（焦散的極亮像素）。

### 為什麼需要參考圖

| 階段 | 怎麼確認算得對 |
|---|---|
| C++ 重構 | 同樣種子，輸出應該**逐位元相同**，用 `cmp` 比較即可。如果編譯參數改變，可能只差浮點捨入，參考第 2 節 `-flto` 的比較方法 |
| GPU | GPU 用不同的亂數產生器和 `float`，圖**一定不會完全相同**。改成和參考圖比較誤差 |

### 誤差指標

誤差在**線性 XYZ** 上計算（`--out-xyz` 的輸出），不用 8-bit 顯示圖。顯示轉換會把負值截成 0，再做 gamma 和 tone mapping，看不出真正的雜訊。

- **relMAE**（平均絕對誤差 ÷ 參考圖平均亮度）：整張圖的主要指標。
- **relRMSE**：會被少數極亮的「螢火蟲」像素主導，跳動很大，僅供參考。

**只看整張圖的 relMAE 不夠。** 這次查到的三個問題，整張圖的 relMAE 幾乎都看不出來：
- CPU SSS 多邊形 bug：example 整張圖平均只差 0.3%。
- GPU float 容許誤差：GPU 和 CPU 的 relMAE 0.4358 對 0.4359。
- `scattering.txt` 立方體和地板重疊。

所以正確性檢查還要加上：

- **逐區比較：** 每個物體所在的區域，或把畫面切成 30 × 30 的區塊，比較平均亮度比。
- **雜訊對照：** 同一個版本換種子互相比。偏差要明顯超過這個比值離 1 的距離才算數。

（舊數據，example）relMAE 和 spp 的關係如下，用來判斷某個 spp 的誤差多大算正常：

| spp | relMAE | relRMSE |
|---|---|---|
| 1 | 1.80 | 7.82 |
| 16 | 1.06 | 2.37 |
| 64 | 0.63 | 2.97 |
| 128 | 0.47 | 1.17 |

參考圖**不能**用來檢查 4096 或 8192 spp 的圖：那些圖的雜訊跟參考圖本身差不多大。

---

## 6. 最終驗證（8192 spp）

speedup 在高 spp 不會變。兩種設定量到的 speedup 應該相同，差別在時間和展示圖的品質：

| | 4096 spp | 8192 spp |
|---|---|---|
| example，1 執行緒，一次 | 約 2.4 小時 | 約 4.7 小時 |
| example，20 執行緒，一次 | 約 10 分鐘 | 約 20 分鐘 |
| 雜訊 | 基準 | 少約 30% |

做法：

- 1 執行緒只跑**一次**。
- 20 執行緒和 GPU 各跑 5 次。
- geometry 的 1 執行緒在 8192 spp 約 19 小時，可能只量 example，其他場景用 256 spp 的 speedup。
- 報告寫明：「256 spp 量到的 speedup 和最終 spp 一致」。

---

## 7. 量測機器注意事項

- **大小核 CPU：** 10 個 Cortex-X925（3.9 GHz）加 10 個 Cortex-A725（2.8 GHz）。
  - 1 執行緒的 baseline 必須用 `taskset` **固定在大核**，否則可能被排到小核，時間會變慢。`benchBaseline.sh` 和 `sppSweep.sh` 都會自動固定在最快的核心（CPU 5）。
  - 理想 speedup **不是 20 倍**，因為一半核心比較慢。
- **共用機器：** 有其他使用者。`benchBaseline.sh` 每次執行前會量 1 秒其他程式的 CPU 使用率。超過 `MAX_BUSY`（預設 5%）會印警告，數字也會記在 `results.csv`。

  不用負載平均值（load average）判斷，因為它在一分鐘內還會包含自己上一次的執行。

  量測期間自己也不要編譯、跑 GPU 測試或其他渲染。
- **工具鏈：** 這台沒有 clang 和 SDL，用 gcc 編譯，並自動加 `-DNO_SDL`（沒有視窗，只能用 `--bench`）。

---

## 8. 怎麼跑

### 編譯

```bash
CC=gcc ./makeMakefile.sh example.c > Makefile
make all
```

### 量 baseline（`benchBaseline.sh`）

```bash
./benchBaseline.sh                        # scenes/ 裡全部場景，256 spp，約 80 分鐘
./benchBaseline.sh example scattering     # 只量指定的場景
SPP=1 RUNS=1 ./benchBaseline.sh           # 快速確認全部能跑
```

| 環境變數 | 說明 | 預設 |
| --- | --- | --- |
| `BIN` | 要計時的執行檔 | `./bin/pathTracing` |
| `SPP` | 每像素取樣數 | 256 |
| `SEED` | 種子 | 42 |
| `THREADS` | 要量的執行緒數，每種跑 `RUNS` 次 | `nproc`（20） |
| `RUNS` | 每種執行緒數跑幾次 | 5 |
| `SINGLE_RUNS` | 1 執行緒跑幾次，0 = 不跑 | 1 |
| `PIN_SINGLE` | 1 = 1 執行緒固定在最快的核心 | 1 |
| `MAX_BUSY` | 其他程式的 CPU 使用率超過多少 % 就警告 | 5 |
| `OUTDIR` | 輸出資料夾 | `benchResults/<日期>_<commit>_spp<SPP>` |

輸出資料夾的內容：

| 檔案 | 內容 | 加進 git |
| --- | --- | --- |
| `info.txt` | 日期、機器、CPU、git commit 與是否有未 commit 的修改、編譯器、編譯參數、執行檔 checksum | 是 |
| `results.csv` | 每次執行：`scene,threads,run,time_s,Msamples_per_s,busy_pct_before` | 是 |
| `summary.txt` | 每個場景、每種執行緒數的中位數、最小、最大，以及 1 執行緒 ÷ N 執行緒 | 是 |
| `<場景>_t<執行緒數>.xyz` | 每種執行緒數第一次執行的圖 | 否（`.gitignore`） |

script 會跑很久，SSH 可能會斷線，建議脫離終端機執行：

```bash
setsid nohup ./benchBaseline.sh > bench.log 2>&1 < /dev/null &
tail bench.log    # 最後一行出現 "results in ..." 就是跑完了
```

### 單次 benchmark

```bash
./bin/pathTracing --bench --scene scenes/example.txt --spp 256 --threads 20 --seed 42 --out-xyz out.xyz
```

輸出一行：

```
BENCH width=720 height=480 spp=256 maxDepth=32 threads=20 seed=42 time_s=... Msamples_per_s=...
```

| 選項 | 說明 | 預設 |
|---|---|---|
| `--bench` | 開啟 benchmark 模式（沒加的話和原版一樣開視窗） | |
| `--scene FILE` | 場景檔（格式見 `SCENE_FORMAT.md`）。沒加就用 `example.c` 內建的場景，跟 `scenes/example.txt` 相同 | 內建場景 |
| `--spp N` | 每像素取樣數 | 64 |
| `--threads N` | 執行緒數 | 1 |
| `--seed N` | 種子 | 42 |
| `--out FILE` | 8-bit 圖（文字格式，用 `toImg.py` 轉 PNG） | 不輸出 |
| `--out-xyz FILE` | 線性 XYZ（binary：兩個 int32 寬高，接著是 寬×高×3 個 float64） | 不輸出 |

1 執行緒要固定在大核：

```bash
taskset -c 5 ./bin/pathTracing --bench --scene scenes/example.txt --spp 256 --threads 1
```

### 其他腳本

- `bench.sh`：舊的執行緒數掃描，只能量內建場景，1 執行緒沒有固定在大核。baseline 2.0 改用 `benchBaseline.sh`。
- `makeRefs.sh`：產生 `references/` 的參考圖。全部 5 個場景約 2 小時，期間 CPU 滿載，不要同時量時間。可以用 `REF_SPP`、`SEEDS`、`THREADS`、`SCENES`、`OUTDIR` 調整。

  ```bash
  setsid nohup ./makeRefs.sh > makeRefs.log 2>&1 < /dev/null &
  ```
- `sppSweep.sh` + `analyzeSpp.py`：舊的 spp 掃描和參考圖（只支援內建場景）。說明在 `sppSweep.sh` 開頭。
- `toImg.py`：把 `--out` 的文字圖轉成 PNG。

```bash
.venv/bin/python toImg.py out.txt out.png
```

### Python 環境

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt    # pillow、numpy、matplotlib
```

---

## 9. 程式改動一覽

渲染核心（`src/render.c` 的 `renderPixel`、`tracePath`）的演算法沒有改。唯一的例外是 SSS 多邊形 bug 的修正。

| 檔案 | 改動 |
|---|---|
| `example.c` | `main` 讀命令列參數；有 `--bench` 就呼叫 `renderBenchmark` |
| `src/pathTracing.c`、`include/pathTracing.h` | 新增 `renderBenchmark`：計時、印 `BENCH` 行、輸出圖；SDL 部分可用 `NO_SDL` 排除 |
| `src/multithreads.c`、`.h` | 新增 `runFixedWorkload`：以列為單位、固定 spp、每列獨立種子。原本的函式沒改 |
| `src/render.c`、`.h` | 新增 `getMeanXYZ`，讀取像素的線性 XYZ 平均值。SSS 隨機漫步改成停在邊界前 `sssBackstep = 10 * error`（bug 修正，見 `CPU_SSS_POLYGON_BUG.md`） |
| `src/scene.c`、`.h` | 場景檔載入器（`--scene`，格式見 `SCENE_FORMAT.md`） |
| `scenes/*.txt` | 5 個量測場景。`scattering.txt` 的 aerogel 立方體上移 1，避免底面跟地板重疊 |
| `makeMakefile.sh` | `CC` 可指定；沒有 SDL 時自動加 `-DNO_SDL`；拿掉 `-flto` |
| `benchBaseline.sh` | baseline 量測腳本（第 8 節） |
| `makeRefs.sh`、`references/` | 參考圖和產生它的腳本（第 5 節） |
| `bench.sh`、`sppSweep.sh`、`analyzeSpp.py` | 舊的量測和分析腳本 |
| `requirements.txt` | 加 numpy、matplotlib |

---

## 10. 待決定 / 待辦

- [x] 最終驗證與展示用 **8192 spp**
- [x] 日常量測改成 **256 spp**，5 個場景
- [x] 量 CPU baseline 2.0（第 2 節）
- [ ] 決定 tag 名稱（建議 `CPU_baseline_2.0`），並建立 tag
- [x] 用 baseline 2.0 的程式，為 5 個場景重新產生參考圖（各兩張 4096 spp，在 `references/`）
- [ ] 把參考圖檢查改成支援場景檔和逐區比較（`sppSweep.sh`、`analyzeSpp.py` 目前只支援內建場景）
- [ ] GPU 版本：修正 float 容許誤差（見 GPUbaseline 分支的 `GPU_FLOAT_EPSILON_BUG.md`），再用同樣的 5 個場景和 256 spp 量 speedup
- [ ] 決定最終要在 GB10 還是 H100 上量，以及報告要不要附 GPU double 的數字
