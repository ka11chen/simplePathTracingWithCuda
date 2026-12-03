# Bug 報告：NEE 的光能量算錯（CPU 與 GPU），以及 GPU float 容許誤差讓不透明球背面發亮

日期：2026-12-02

## 摘要

**CPU 和 GPU 都錯了，而且錯的地方一樣。** GPU 是照 CPU 移植的，所以 GPU 跟 CPU 參考圖一致，只代表移植忠實，不代表結果正確。用兩個有解析解的場景檢查後，發現 CPU 的 `tracePath` 有三個 bug，GPU 全部照樣繼承；GPU 另外還有一個 float 精度造成的問題。

| # | 位置 | 問題 | 影響 |
| --- | --- | --- | --- |
| 1 | CPU `tracePath`、GPU `shadeKernel` Case 1 | 光線打不到任何東西時回傳 0，把前面幾次反彈用 NEE 收集到的光全部丟掉 | 開放場景嚴重偏暗 |
| 2 | CPU `sampleNEE`、GPU `prepareNEE` | 在整顆燈的球面上選點，遮擋測試又跳過目標燈，燈的**背面**也照得到東西 | 直接光照約變兩倍 |
| 3 | CPU `tracePath`、GPU `shadeKernel` | NEE 寫在「下一個方向抽樣成功」之後，抽樣失敗（或 SSS 漫步死掉）時，這一點的直接光照也被丟掉 | 粗糙度 1 的塑膠，第一次反彈約 9% 的直接光照不見 |
| 4 | GPU `src/gpu_common.cuh`（只有 GPU） | float 版的容許誤差跟 float 精度同一個數量級，新光線有時從表面的錯誤一側出發 | 不透明球背對燈的那一面發亮；`01` 場景 GPU 比 CPU 暗 4.6% 的原因 |

- **確認方式：** 一面被小球形燈照亮的白牆、一顆只有一盞燈照亮的白球，兩者都有解析解。修正前 CPU 和 GPU 的牆都只有理論值的 2%；四個問題都修正後，CPU 和 GPU 都在 1% 以內，球背面是 0。
- **影響：** 原本 `references/` 裡的 CPU 參考圖帶著 bug 1–3，**已經用修正後的 CPU 重新產生**（含 `mac_desktop`）。修正後各場景整張圖的平均亮度變化從 −12%（diffuse）到 +96%（01）。
- **修正狀態（已合併並 push 到 `CPU-baseline`、`GPUbaseline`）：**
  - CPU：分支 `fix/nee-energy`（從 `origin/CPU-baseline` `0f27f93`），commit `8fab37e`。
  - GPU：分支 `fix/nee-energy-gpu`（從 `origin/GPUbaseline` `9bbd898`），commit `f6880ea`（同 CPU 的修正，`src/render.c`）、`da7dbe6`（GPU 的 bug 1–3）、`e64bf52`（bug 4，採用 [GPU_FLOAT_EPSILON_BUG.md](GPU_FLOAT_EPSILON_BUG.md) 的修法 A）。
- **建議：** 跟隊友確認修法，重新量 CPU baseline 和 GPU 加速比。

## 症狀：場景 01 的 GPU 比 CPU 暗

在 nano5 H100 上比較 GPU（wavefront）與 CPU 參考圖（2×4096 spp）時，其他四個場景都一致，只有 `01` 不一致：

| 場景 | GPU ÷ CPU 參考圖 − 1，整張圖平均（X Y Z） | 雜訊（CPU 兩個種子互比） |
| --- | --- | --- |
| diffuse | −0.23% −0.24% −0.15% | 約 0.01% |
| example | −0.40% −0.44% −0.47% | 約 0.1% |
| geometry | +0.01% +0.05% +0.01% | 約 0.01% |
| scattering | −0.43% −0.37% −0.23% | 約 0.05% |
| **01** | **−4.58% −4.61% −0.63%** | **0.03%** |

- 256 spp 和 2000 spp 的偏差差不多（−4.2% 對 −4.6%），不會隨 spp 消失，所以是系統性的差異。
- 舊的 megakernel 版（`GPU_prof`）也有同樣的偏差，所以不是 wavefront 改寫造成的。
- 偏差集中在某些物體上，有的偏暗 15–35%，有的反而偏亮。

## 調查過程

1. **縮小場景。** 用本機 GB10 加 CPU-baseline binary，把 `01` 一點一點拿掉東西再比：拿掉全部 31 顆球就一致（+0.07%）；燈的數量、`scale=`、色溫、材質、粗糙度都不是原因。最後縮到**只有一顆白色不透明球和一盞燈**（`single_sphere.txt`），GPU 比 CPU 亮 93–1221%，依球和燈的大小而定。
2. **看畫面。** GPU 會照亮球**背對燈的那一面**。開放場景裡只有一顆凸的球，那一面理論上必須是黑的，所以 GPU 錯了。
3. **拿解析解檢查 CPU。** 原本以為 CPU 是對的，但單球場景的 CPU 畫面也很怪：一顆被燈直接照亮的漫反射球，128 spp 應該很平滑，CPU 卻只有零星的亮點。於是另外做了有解析解的白牆場景，結果 **CPU 和 GPU 都只有理論值的 2%**。
4. **在 CPU 裡加計數器。** NEE 每一次呼叫都成功（沒有被擋住，MIS 權重和 Beer 衰減都是 1），光卻沒有進到像素，於是找到 bug 1。修掉 bug 1 後牆變成理論值的 1.83 倍，數值積分確認「連燈的背面一起算」正好是 2 倍，於是找到 bug 2。剩下的 −8% 對應到 NEE 呼叫次數少了 9.35%，於是找到 bug 3。
5. **回到 GPU。** 把 bug 1–3 移植到 GPU 後牆通過了，但球背面仍然發亮。在 shadow kernel 裡印出光線，發現從球面朝內射的 shadow ray 全部都有被擋住，所以光不是從 shadow ray 漏進來的。真正的原因是 bug 4：有些反彈的起點落在不透明球的**內部**，路徑在球裡面彈來彈去，再從面向燈那一側的內壁，透過穿透方向的 NEE 拿到光。

## 解析測試

兩個場景都只有一盞燈，而且是開放場景，沒有東西會讓光線反彈兩次，所以可以直接算出正確答案。比的都是 Y 通道。

### 測試一：白牆

場景（附錄的 `wall.txt`）：一面很大的白牆在 z = −1000，面向相機；一盞半徑 R = 20 的球形燈，球心在牆前 d = 200 的地方。

同一張圖裡取兩個像素相除：燈正後方那一點的牆，以及直接看到燈的像素（值就是燈的輻射亮度 L）。兩者經過同一套「波長 → XYZ」轉換，所以比值跟光譜、色溫都無關。

- 牆上正對燈的那一點收到的照度有精確解：`E = π · L · (R/d)²`。
- `whitePlastic` 的 baseColor 固定是 0.8，折射率固定是 1.5，菲涅耳 F ≈ 0.04，都不隨波長改變。粗糙度 1（α = 1）時 GGX 的 D = 1/π，鏡面項化簡成 `F / (2π (N·L + N·V))`，只佔 1.3%。
- 預期 `牆 ÷ 燈 = [0.8 (1 − F) + 鏡面項] · (R/d)² ≈ 0.007781`。照渲染器實際用的 BSDF 公式對燈的正面逐點數值積分，得到 **0.007787**。
- 取值範圍：燈取圓盤內部約 94 個像素，牆取 5×5 個像素。4096 spp 下判斷標準是 ±2%。

### 測試二：白球

場景（附錄的 `sphere.txt`）：一顆半徑 100 的不透明白球，一盞半徑 15 的燈在右上前方。

- **背對燈的那一面**（燈整顆在地平線以下）：必須**完全是 0**。
- **面向燈的那一面**（燈整顆在地平線以上）：`L_out / L = π · f(l, v) · (R/D)² · cosθ`，其中 D 是到燈中心的距離，f 是上面的 BSDF。逐像素算出預期值後加總比較。
- 離輪廓太近的像素、燈剛好跨在地平線上的像素都不算。

### 結果

| 版本 | 牆，與解析值的誤差 | 球背面（必須是 0） | 球面向燈那面，誤差 |
| --- | --- | --- | --- |
| CPU 原始（`4af65fa` 的 binary） | **−97.91%** | 0 | **−99.16%** |
| GPU 原始（`9bbd898`） | **−97.94%** | **99.3% 的像素不是 0** | **−92.37%** |
| CPU，只修 bug 1 | +83.12% | | |
| CPU，修 bug 1、2 | −8.18% | | |
| CPU，修 bug 1–3（`fix/nee-energy`） | **+0.86%** | **0** | **−0.33%** |
| GPU，修 bug 1–3（`da7dbe6`） | +0.88% | 99.9% 的像素不是 0 | −9.23% |
| GPU，修 bug 1–4（`e64bf52`） | **+0.88%** | **0** | **−0.27%** |

## 各個 bug

### Bug 1：光線逃出場景時，前面收集的光被丟掉

CPU `src/render.c` 的 `tracePath`：

```c
// case 1: collide with nothing.
if (firstCollideObject == NULL && firstCollideSource == NULL) {
    return 0.0;
}
```

`intensity` 裡已經有前面幾次反彈用 NEE 收集到的直接光照，`return 0.0` 把它整個丟掉。封閉的箱子（`diffuse`）光線逃不出去，所以幾乎不受影響；開放場景（`01`、`example`、`scattering`、`mac_desktop`）影響很大。GPU 的 `shadeKernel` Case 1 照抄了這個行為（只把樣本數加一）。

**修法：** CPU 改成 `break`（之後 `return intensity`）；GPU 改成 `flushSampleToPixel(..., curPool.intensity[idx], ...)`。

### Bug 2：燈的背面也被算進直接光照

CPU 的 `sampleNEE` 用 `randomPoint` 在整顆燈的球面上均勻選點，`visibilityTest` 又跳過目標燈本身（`if (sources[i] == src) continue;`），`lightCos` 還取了絕對值。所以選到燈背面的點時，光線「穿過燈自己」也算照得到。

數值積分（燈 R = 20、距離 d = 200，牆上正對燈的那一點）：

| 只算燈的正面 | 正面加背面 |
| --- | --- |
| E ÷ πL(R/d)² = 1.0000 | 2.0002 |

實際只多出 83% 而不是 100%，是因為背面那一半的 NEE 樣本還乘了一個小於 1 的 MIS 權重。

**修法：** 在計算 BSDF 之前，如果 `lightN · l ≥ 0`（選到的點背對著照明點）就回傳 0。抽樣的機率密度仍然是 1 / 燈的表面積，跟 `pNEE` 在 MIS 裡用的一致，所以不用改別的地方。GPU 的 `prepareNEE` 加同樣的判斷。

### Bug 3：下一個方向抽樣失敗時，直接光照也一起不見

CPU 的 `tracePath`：

```c
NextSimulationData BSDFnxt = sampleBSDF(...);
if (BSDFnxt.scalingFactor < error) break;   // 抽樣失敗就結束
...
sampleNEE(...);                              // NEE 在這之後
```

`sampleBSDF` 失敗的情況包括：GGX 抽到 `v·m ≤ 0`、鏡面反射方向落到表面以下、SSS 漫步死掉。這時這一點的直接光照應該照算（它跟下一個方向抽不抽得到無關），卻被跳過了。在白牆場景裡，第一次反彈有 **9.35%** 的樣本是這樣（44,790 / 479,233）。

**CPU 修法：** 把 NEE 移到 `sampleBSDF` 之前。NEE 需要的 `n1`、`n2`、交點，改成在 `tracePath` 裡直接算（跟 `sampleBSDF` 的算法一樣）。

**附帶的行為改變：** 原本傳給 NEE 的衰減係數 `extinctionFactor`，是 `sampleBSDF` 改過之後、「下一條光線」所在介質的值；移到前面以後，用的是「目前光線」所在介質的值。反射方向的 shadow ray 本來就走在目前的介質裡，所以新的行為才正確。這只會影響有吸收的透明或 SSS 物體，而且只在 BSDF 抽到穿透、NEE 是反射的情況。

**GPU 修法：** GPU 是 wavefront 架構，NEE 原本在 `emitSurvivingOrDyingBounce` 裡準備，shadow ray 的結果要等 `intersectShadowKernel` 才知道。改法：

- `shadeKernel` 在 GGX 抽樣之前呼叫 `prepareNEE`（用目前介質的衰減係數），之後所有出口都帶著這條 shadow ray：
  - 路徑繼續：跟原本一樣，結果加到下一輪的路徑上（`nxtPool.intensity[dst]`）。
  - 抽樣失敗、路徑在這裡結束：跟原本「死掉的路徑」一樣，等遮擋測試完再把整條路徑寫進像素（新的 `endPath`）。
  - 路徑進入 SSS 漫步：這時還不知道它最後會活著還是死掉，所以 shadow ray 用新的模式 `SHADOW_ADD_ONLY` 排進佇列，只把 NEE 的光加到像素上、**不增加樣本數**（新的 `addToPixel`）。樣本數在漫步結束時才算一次。像素值是「總和 ÷ 樣本數」，所以這樣拆開加的結果完全相同。
- `emitSurvivingOrDyingBounce` 改成接收已經準備好的 shadow ray；SSS 漫步結束時傳入空的，因為 NEE 已經做過了。
- SSS 的 context 不再需要交點位置和 pure-delta 旗標，所以拿掉了。
- 每條路徑每一輪最多仍然只有一條 shadow ray，佇列容量不用改。

### Bug 4（只有 GPU）：float 容許誤差太小，不透明球背面發亮

GPU 的 kernel 刻意用 float（沒有定義 `GPU_DOUBLE`），容許誤差是：

| 名稱 | 原本 | 修正後 |
| --- | --- | --- |
| `GPU_T_EPS` | 1e-4 | 1e-3 |
| `GPU_MOVE_EPS` | 2e-4 | 2e-3 |
| `GPU_SSS_BACKSTEP` | 5e-4 | 5e-3 |

從相機到球大約 1100 單位，float 算出來的交點誤差約 1e-4，跟 `GPU_MOVE_EPS` 同一個數量級。在 shadow kernel 裡印出的光線，起點離球面只有 1e-5 到 6e-5，而且有時在錯的那一側。結果：

1. 有些反彈的起點落在不透明球的**內部**。`whitePlastic` 的折射率虛部是 0（完全不吸收），路徑就在球裡面彈來彈去，從面向燈那一側的內壁透過穿透方向的 NEE 拿到光，背面因此發亮。
2. 面向燈那一側，有些 NEE 的起點也在內部，shadow ray 被自己擋住，所以那一側暗了約 9%。

只把 `GPU_MOVE_EPS` 放大 10 倍，球背面就變回 0、面向燈那一側 −0.27%。最後採用 [GPU_FLOAT_EPSILON_BUG.md](GPU_FLOAT_EPSILON_BUG.md) 建議的修法 A（三個值都放大 10 倍），結果跟只放大 `GPU_MOVE_EPS` 一樣，而且那份報告已經用不同大小的 SSS 球驗證過。`MOVE_EPS > T_EPS`、`SSS_BACKSTEP > T_EPS` 的關係仍然成立，已寫進 `gpu_common.cuh` 的註解。

這也解釋了場景 01 的 −4.6%：`01` 有很多不透明球，GPU 在每顆球上都有這種漏光和自我遮擋，有的變暗、有的變亮。

## 正式場景的驗證

拿修正後的 GPU 跟修正後的 CPU 比（本機 GB10；01、diffuse、example、scattering 256 spp，geometry 128 spp，mac_desktop 32 spp；種子 11）。雜訊底線是 CPU 換種子（12）互比。

- **整張圖平均：** Y 通道 GPU ÷ CPU − 1。
- **偏差區塊：** 把畫面切成 16×16 的區塊，排除最暗的 20%，計算偏差超過 5% 的區塊比例。低 spp 時這個比例主要反映雜訊，要跟雜訊底線比。

| 場景 | 雜訊底線（CPU 換種子） | GPU 只修 bug 1–3 | GPU 修 bug 1–4 |
| --- | --- | --- | --- |
| 01 | +0.13%，區塊 4.2% | **−4.10%**，區塊 25.3% | −0.02%，區塊 5.3% |
| diffuse | +0.02%，區塊 2.5% | −0.19%，區塊 5.6% | −0.01%，區塊 1.8% |
| example | +0.00%，區塊 19.7% | −0.24%，區塊 18.8% | −0.03%，區塊 17.7% |
| geometry | −0.04%，區塊 12.1% | +0.05%，區塊 12.7% | +0.05%，區塊 12.5% |
| scattering | −0.04%，區塊 15.6% | −0.50%，區塊 16.6% | **−0.23%**，區塊 15.4% |
| mac_desktop（新版場景檔） | +0.31%，區塊 58.3% | −0.82%，區塊 61.4% | +0.20%，區塊 60.0% |

除了 scattering，修正後的 GPU 都落在 CPU 自己的雜訊範圍內。所有輸出都沒有 NaN 或 Inf。

**compute-sanitizer memcheck**（2 spp，解析度刻意不是 8×4 的倍數），全部 0 錯誤：

- 修 bug 1–4 的版本：scattering 163×101、example 163×101、mac_desktop 163×101、sphere 101×77。
- 只修 bug 1–3 的版本（shadow queue 的改動都在這一版）：scattering、01、mac_desktop 163×101，geometry 120×80，sphere 101×77。

**速度**（GB10，修正前 `9bbd898` 對修正後，交錯各跑 3 次，秒）：

| 場景 | 修正前 | 修正後 |
| --- | --- | --- |
| 01，256 spp | 0.518–0.535 | 0.517–0.522 |
| scattering，256 spp | 1.120–1.135 | 1.115–1.125 |
| example，256 spp | 1.066–1.084 | 1.095–1.104 |
| mac_desktop，64 spp | 0.461–0.496 | 0.450–0.498 |

example 慢了約 2%，其他場景在雜訊範圍內。01 和 mac_desktop 是在只修 bug 1–3 的 build 上量的；容許誤差不影響速度（另見 GPU_FLOAT_EPSILON_BUG.md）。

## 影響

- **參考圖：** 舊的 CPU 參考圖（2×4096 spp）帶著 bug 1–3，已經用修正後的 CPU 重新產生（CPU-baseline `75dc688`，GPUbaseline 也複製了一份）。6 個場景用 30 執行緒共約 13 小時，其中 `mac_desktop` 每個種子約 5 小時。新參考圖跟舊的比，整張圖 Y 平均：01 +96.2%、diffuse −12.3%、example +17.4%、geometry +16.3%、scattering +15.7%，跟下表 64 spp 的估計一致。
- **畫面亮度：** 修正後的 CPU（64 spp）跟舊參考圖比，Y 通道平均：

  | 01 | diffuse | example | geometry | scattering |
  | --- | --- | --- | --- | --- |
  | +96.2% | −12.4% | +17.4% | +16.4% | +15.6% |

  依舊亮度調好的曝光或色調對應，可能需要重新調整。
- **之前的正確性檢查：** 「GPU 跟 CPU 參考圖的 relMAE 一致」只證明 GPU 忠實移植了 CPU。這次的 bug 1–3 兩邊都有，所以那種比對抓不到。
- **CPU baseline 與加速比：** CPU 修正後每個樣本的工作量略有改變（例如燈背面的樣本提早結束，NEE 在抽樣失敗時也會做），CPU baseline 的時間要重新量。

## 尚未解決

- [ ] **scattering −0.23%：** 修正後的 GPU 比 CPU 暗 0.23%，超過雜訊底線（±0.04%），放大容許誤差也沒有改變。可能跟 [GPU_FLOAT_EPSILON_BUG.md](GPU_FLOAT_EPSILON_BUG.md) 提到的 aerogel 立方體有關，還沒查。
- [ ] **H100 沒測：** 這次的驗證都在 GB10（sm_121）上做。正式比較用的 nano5 H100（sm_90）還沒用修正後的版本跑過。
- [ ] **容許誤差是固定值：** 修法 A 仍然跟場景大小綁在一起，座標更大的場景可能又不夠。隨座標大小縮放的修法 B 沒有做。
- [ ] **mac_desktop 只比了 32 spp：** 區塊比例的雜訊很大，只能看整張圖平均。
- [ ] 解析測試的場景和檢查方法目前只寫在這份報告裡，沒有放進 repo 當回歸測試。

## 建議的下一步

- [ ] 跟寫 CPU、GPU 程式的隊友確認四個修法，特別是 bug 3 附帶的衰減係數行為改變，以及 GPU 新增的 `SHADOW_ADD_ONLY` 模式。
- [x] 合併 `fix/nee-energy` 到 `CPU-baseline`、`fix/nee-energy-gpu` 到 `GPUbaseline`。
- [x] 用修正後的 CPU 重新產生 `references/`（含 `mac_desktop`）。
- [ ] 重新量 CPU baseline，以及 [BENCHMARK.md](BENCHMARK.md) 參考圖品質表裡「CPU 256 spp 對參考圖的 relMAE」那一欄。
- [ ] 在 nano5 H100 上重新跑 GPU 的計時與正確性比對。
- [ ] 考慮把兩個解析測試加進 repo，作為能量守恆的回歸測試。

## 附錄：環境、場景檔與重現方式

| 項目 | 版本 |
| --- | --- |
| CPU 原始 | `origin/CPU-baseline`，產生舊參考圖的 binary（sha256 開頭 `6996e16382d58981`），20 執行緒 |
| CPU 修正後 | `fix/nee-energy` `8fab37e`，gcc `-O2 -DDOUBLE_AS_REAL`，20 執行緒 |
| GPU 原始 | `origin/GPUbaseline` `9bbd898`，`CUDA_ARCH=sm_121`，float |
| GPU 修正後 | `fix/nee-energy-gpu` `e64bf52`，`CUDA_ARCH=sm_121`，float |
| 機器 | NVIDIA GB10，aarch64 20 核心，CUDA 13.0 |
| 最初發現 | nano5 H100（sm_90），Slurm job 512818、512997、513280 |

白牆場景 `wall.txt`：

```
pathtracer-scene 1
resolution 400 300
camera -200 200 -150 150 0 500        # pinhole at (0, 0, 500), looking toward -z
material air air
material white whitePlastic
interface wallI white air roughness=1
convex wallI  -3000 -3000 -1000   3000 -3000 -1000   3000 3000 -1000   -3000 3000 -1000
light 300 0 -800 20 blackbody=6500     # R = 20, distance to wall d = 200
```

- 燈的圓盤中心在第 150 列、第 315.4 欄，半徑約 7.7 像素；燈正後方的牆在第 150 列、第 300 欄。
- 預期 `牆 ÷ 燈 = 0.007787`。

白球場景 `sphere.txt`：

```
pathtracer-scene 1
resolution 400 300
camera -200 200 -150 150 0 500
material air air
material white whitePlastic
interface ballI white air roughness=1
sphere ballI  0 0 -600 100
light 180 120 -500 15 blackbody=6500
```

- 燈的圓盤中心在第 89.5 列、第 290 欄。
- GPU 的像素對應：第 `row` 列對應 `y = H − 1 − row`，`y` 從 `startY` 往 `endY` 增加，所以第 0 列是畫面最上方（`endY`）。

縮小到單球的重現場景 `single_sphere.txt`（相機跟 `01` 一樣）：

```
pathtracer-scene 1
resolution 600 400
camera -165 165 -32 188 0 440
material air air
material white whitePlastic
interface porcelain white air roughness=1
sphere porcelain 396 94 -800 100
light 180 480 -660 68 blackbody=13500 scale=0.8
```

修正前，這個場景 128 spp 時 GPU 整張圖平均比 CPU 亮約 285%。

執行方式（在各自的 repo 根目錄）：

```sh
./bin/pathTracing --bench --scene wall.txt   --spp 4096 --threads 20 --seed 1 --out-xyz wall.xyz    # CPU
./bin/pathTracing --bench --scene sphere.txt --spp 4096 --seed 1 --out-xyz sphere.xyz             # GPU
```

`.xyz` 檔先寫寬、高（各一個 int32），再依序寫每個像素的 X、Y、Z（各一個 float64），從最上列開始。
