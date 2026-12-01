# Bug 報告：GPU float 版的容許誤差太小，SSS 小球偏暗

日期：2026-12-01

## 摘要

**GPU float 版（GPUbaseline 預設）渲染有次表面散射（SSS）材質的球時，球越小越暗。** 半徑 30 的球比 CPU 暗 6–8%，半徑 50 暗 4–5%，半徑 80 以上大致正常。

- **原因：** `src/gpu_common.cuh` 裡 float 版的三個容許誤差（1e-4 到 5e-4），跟 float 在場景座標範圍（300–1000）的精度（約 3e-5 到 6e-5）只差幾倍。算出來的交點位置誤差，可能跟「離開表面要推開的距離」一樣大。
- **確認方式：**
  - GPU double 版跟 CPU 一致。
  - GPU float 版只要把這三個值放大 10 倍，也跟 CPU 一致，速度不變。
  - 放大後，example、scattering 場景的其他物體都沒有變差。
- **影響：** 跟材質無關，marble、pinkMarble 都一樣。整張圖的平均和 relMAE 幾乎看不出來（整張圖平均差 0.2–0.6%），只有看物體所在的區域才看得到。
- **建議：** 修改 GPU float 版的容許誤差。可以先直接放大，或改成隨座標大小縮放的做法。修法需要跟寫 GPU 程式的隊友討論。

這個 bug 跟 [CPU_SSS_POLYGON_BUG.md](CPU_SSS_POLYGON_BUG.md)（CPU 的多邊形網格漏掉出口面）無關，是 GPU 這邊獨立的問題。調查 CPU 那個 bug 時，修好以後才看出這個差異。

## 症狀

修正 CPU 的多邊形 bug 之後，再拿 GPU 跟修正版 CPU 比，幾個場景的 SSS 球在 GPU 上都偏暗，而且跟球的大小有關：

| 場景 | 球 | spp | GPU float ÷ 修正版 CPU（兩個種子） | 雜訊（CPU 換種子） |
| --- | --- | --- | --- | --- |
| scattering（aerogel 立方體上移版） | pinkMarble 半徑 50 | 1024 | 0.941 / 0.946 | 1.002 |
| 交換測試 | pinkMarble 半徑 60 | 256 | 0.961 / 0.971 | 0.996 |
| 交換測試 | marble 半徑 60 | 256 | 0.979 / 0.993 | 1.013 |
| example | pinkMarble 半徑 72 | 256 | 0.983 / 0.990 | 1.005 |
| scattering（aerogel 立方體上移版） | pinkMarble 半徑 110 | 1024 | 1.002 / 1.000 | 1.000 |

一開始以為是 pinkMarble 的問題，所以先比對了材質：pinkMarble 的折射率 n、吸收係數 k、散射係數 σs 的分段公式，以及 Henyey-Greenstein 相位函數（g = 0.9）的抽樣方式。CPU（`src/textures.c`）和 GPU（`src/gpu_render.cu` 的 `evalRefractiveIndex`、`evalSigmaS`、`samplePhaseDirection`）都一致。

## 驗證

### 測試一：球的大小，float 與 double

做了一個測試場景（附錄的 `radius.txt`）：下排三顆 pinkMarble 球，上排三顆 marble 球，半徑分別是 30、50、80，粗糙度都設成 0.4。相機、地板、牆、光源都跟 example 場景一樣。

512 spp，種子 7 / 8：

| 球 | GPU float ÷ CPU | GPU double ÷ CPU | GPU float 容許誤差 ×10 ÷ CPU | 雜訊（CPU 換種子） |
| --- | --- | --- | --- | --- |
| pinkMarble r30 | **0.937 / 0.934** | 0.999 / 0.987 | 1.004 / 0.995 | 0.991 |
| pinkMarble r50 | **0.950 / 0.949** | 0.995 / 0.993 | 0.989 / 0.992 | 0.997 |
| pinkMarble r80 | 0.994 / 0.989 | 0.991 / 0.997 | 0.994 / 0.994 | 0.998 |
| marble r30 | **0.925 / 0.918** | 1.011 / 0.997 | 1.003 / 0.994 | 0.993 |
| marble r50 | **0.963 / 0.954** | 1.008 / 1.008 | 1.003 / 1.005 | 0.994 |
| marble r80 | 0.982 / 0.994 | 0.986 / 1.007 | 0.991 / 1.009 | 1.015 |
| 整張圖平均 | 0.994 / 0.994 | 0.999 / 0.999 | 0.999 / 1.000 | 1.000 |

- marble 和 pinkMarble 都一樣，所以跟材質無關。
- 換成 double 就正常，所以是 float 精度的問題。
- 只放大容許誤差也正常，所以問題出在容許誤差跟 float 精度太接近。

執行時間（512 spp，720×480，GB10）：

| 版本 | 時間（秒） |
| --- | --- |
| GPU float | 1.07 / 1.08 |
| GPU float，容許誤差 ×10 | 1.08 / 1.06 |
| GPU double | 23.2 / 23.2 |
| CPU，20 執行緒 | 9.6 / 9.6 |

GPU double 比 float 慢約 22 倍，不適合當修法。放大容許誤差則完全不影響速度。

### 測試二：放大容許誤差會不會影響其他物體

用 example 場景（256 spp，種子 7 / 8），以及 aerogel 立方體上移 1 單位的 scattering 場景（1024 spp，種子 11 / 12）測試。

上移是為了避開立方體底面跟地板重疊的問題，詳見 CPU 報告的「驗證」一節。

| 場景 | 物體 | 原 GPU float ÷ CPU | 容許誤差 ×10 ÷ CPU | 雜訊（CPU 換種子） |
| --- | --- | --- | --- | --- |
| example | pinkMarble 球（r72） | 0.983 / 0.990 | 0.999 / 1.006 | 1.005 |
| example | 鑽石網格 | 1.001 / 0.997 | 1.000 / 0.997 | 0.999 |
| example | 藍寶石網格 | 0.990 / 0.990 | 0.991 / 0.990 | 0.988 |
| example | 玻璃立方體 | 0.992 / 1.013 | 0.992 / 1.013 | 1.013 |
| example | aerogel 立方體 | 1.001 / 1.000 | 1.000 / 1.000 | 0.992 |
| example | 金蘋果 | 0.998 / 0.998 | 1.000 / 1.000 | 1.000 |
| example | 整張圖平均 | 0.998 / 0.998 | 1.000 / 1.000 | 1.000 |
| scattering | pinkMarble 球（r50） | 0.941 / 0.946 | 0.998 / 1.002 | 1.002 |
| scattering | pinkMarble 球（r110） | 1.002 / 1.000 | 0.998 / 0.996 | 1.000 |
| scattering | 鑽石網格（marble） | 1.002 / 1.000 | 1.002 / 1.000 | 0.994 |
| scattering | marble 立方體 | 1.000 / 1.016 | 1.001 / 1.019 | 0.992 |
| scattering | aerogel 立方體 | 0.965 / 0.982 | 0.966 / 0.983 | 1.026 |
| scattering | 整張圖平均 | 0.998 / 0.997 | 1.000 / 1.000 | 1.000 |

- SSS 小球恢復正常，其他物體的比值幾乎沒變。
- 有些格子新舊版本的數字一模一樣（例如玻璃立方體），原因是兩個 GPU 版本用同一套隨機數，光線走同樣的路。這只代表那些物體不受容許誤差影響，不是獨立的證據。
- 整張圖的 relMAE 在修正前後幾乎相同：example 0.4358 對 0.4359，scattering 0.2262 對 0.2262。**只看 relMAE 看不出這個 bug。**

## 原因

`src/gpu_common.cuh`（GPUbaseline `7e5f237`）裡的容許誤差：

| 名稱 | 用途 | float | double |
| --- | --- | --- | --- |
| `GPU_T_EPS` | 求交時，比這個距離更近的交點不算 | 1e-4 | 1e-6 |
| `GPU_MOVE_EPS` | 光線打到表面後，新起點沿法向量推開的距離（`fixedNextStart`） | 2e-4 | 1e-4 |
| `GPU_SSS_BACKSTEP` | SSS 漫步碰到邊界時，停在邊界前的距離 | 5e-4 | 2e-6 |

float 只有 24 位有效位元。在場景座標的範圍內，相鄰兩個 float 的間距如下：

| 座標大小 | 相鄰 float 的間距 |
| --- | --- |
| 256–512 | 約 3.1e-5 |
| 512–1024 | 約 6.1e-5 |

交點是用 `ray.start + t * ray.direction` 算出來的。座標本身和 `t`（可達數百）都會帶進捨入誤差，誤差可能達到 1e-4 左右，跟 `GPU_T_EPS`、`GPU_MOVE_EPS` 同一個數量級。

結果光線的新起點可能落在表面錯誤的一側。例如本來要推進球內，實際上還在球外。下一次求交就會漏掉或多算一次邊界。

**作為對照：** CPU 版本切換成 float 時（`src/base.h` 沒有定義 `DOUBLE_AS_REAL`），容許誤差 `error` 會從 1e-6 改成 1e-3。也就是說，CPU 程式本來在 float 下就用 1e-3 等級的容許誤差。GPU float 版用的值小了 2 到 10 倍。

**還沒確定的部分：**

- 三個值是一起放大的，沒有逐一測試是哪一個造成的。
- 為什麼球越小影響越大，還沒有驗證。推測是小球的光線在內部走的路比較短，碰到邊界的事件占的比例比較高，每次碰邊界都有機會出錯。

## 影響

- **正確性：** 所有用 GPU float 渲染、含有小型 SSS 球的場景，球的區域都會偏暗。example 場景的 pinkMarble 球（r72）偏暗 1–2%，scattering 場景的 pinkMarble 小球（r50）偏暗 5–6%。
- **評分：** 整張圖的 relMAE 幾乎看不出來，所以目前的品質檢查不會擋下這個 bug。但只要有人逐區比較，就會發現 GPU 跟 CPU 不一致。
- **速度：** 修正後不影響速度。
- **其他形狀：** 這次只測了球。網格在放大容許誤差前後沒有差別，但這是因為網格的面是平的，不代表網格完全不受 float 精度影響。

## 建議的修法

| 修法 | 改動 | 優點 | 風險 |
| --- | --- | --- | --- |
| A：直接放大 float 版的三個值（例如 ×10：1e-3、2e-3、5e-3） | `src/gpu_common.cuh` 三行 | 最簡單；已驗證 example、scattering 場景和球的大小測試 | 固定值仍跟場景尺度綁在一起；很薄的物體、很靠近的兩個表面，可能被跳過 |
| B：推開距離隨座標大小縮放 | `fixedNextStart` 和 SSS 停止點的計算方式 | 不受場景大小影響，業界常用 | 改動較大，要重新驗證所有場景 |

修法 B 可參考 Ray Tracing Gems 第 6 章〈A Fast and Robust Method for Avoiding Self-Intersection〉（Wächter & Binder，2019）。

不論用哪種修法，修完都要：

- [ ] 跟寫 GPU 程式的隊友確認修法
- [ ] 用 `radius.txt`、example、scattering 三個場景，逐區比較 GPU 和 CPU
- [ ] 確認容許誤差 `BACKSTEP > T_EPS` 和 `MOVE_EPS > T_EPS` 的關係仍然成立
- [ ] 在 `src/gpu_common.cuh` 的註解寫明這些值的關係，以及為什麼 float 需要比較大的值

## 附錄：環境、量測方法與重現步驟

| 項目 | 版本 |
| --- | --- |
| CPU | `origin/main` `d68313b`，再加上 CPU 多邊形 bug 的一行修正（球不受那個 bug 影響），gcc，`-O2 -flto -DDOUBLE_AS_REAL`，20 執行緒 |
| GPU float | `origin/GPUbaseline` `7e5f237`，`CUDA_ARCH=sm_121` |
| GPU double | 同上，加 `GPU_DOUBLE=1` |
| GPU float 容許誤差 ×10 | 同 GPU float，`src/gpu_common.cuh` 的 float 版改成 `GPU_T_EPS = 1e-3f`、`GPU_MOVE_EPS = 2e-3f`、`GPU_SSS_BACKSTEP = 5e-3f` |
| 機器 | NVIDIA GB10，aarch64 20 核心，CUDA 13.0 |

量測方法：

- 輸出 `.xyz`（每個像素的 XYZ，float64），直接比數值。
- **區域亮度比**：用相機投影算出物體在畫面上的位置，只取物體中心 60% 的方框，比較 Y 通道的平均。
- **雜訊對照**：同一個版本換種子互相比，偏差要明顯超過這個比值離 1 的距離才算數。

球大小測試場景（`radius.txt`）：

```
pathtracer-scene 1
# Sphere-size test: bottom row pinkMarble, top row marble; radii 30 / 50 / 80 left to right; roughness 0.4.
resolution 720 480
camera 144 576 172.79999999999998 460.79999999999995 -160 720
material air air
material white whitePlastic
material marble marble
material pink pinkMarble
interface groundI white air roughness=1
interface marbleI marble air roughness=0.4
interface pinkI pink air roughness=0.4
convex groundI 1440 160 240  1440 160 -480  -720 160 -480  -720 160 240
convex groundI 1440 160 -480 1440 720 -480  -720 720 -480  -720 160 -480
sphere pinkI   150 250 -336 30
sphere pinkI   360 250 -336 50
sphere pinkI   570 250 -336 80
sphere marbleI 150 430 -336 30
sphere marbleI 360 430 -336 50
sphere marbleI 570 430 -336 80
light 0   480 -192 72  blackbody=2800
light 360 240 -462 18  blackbody=5500
light 720 480 -192 72  blackbody=9500
light 0   480 0    180 blackbody=5500
```

重現指令（在專案根目錄）：

```bash
# CPU（main）
./bin/pathTracing --bench --scene radius.txt --spp 512 --threads 20 --seed 7 --out-xyz cpu7.xyz
# GPU float（GPUbaseline）；double 版用 GPU_DOUBLE=1 重新產生 Makefile 再編譯
./bin/pathTracing --bench --scene radius.txt --spp 512 --seed 7 --out-xyz gpu7.xyz
```
