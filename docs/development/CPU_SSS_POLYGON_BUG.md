# Bug 報告：CPU 次表面散射在多邊形網格漏掉出口面

日期：2026-12-01

## 摘要

**錯的是 CPU 版本（main），不是 GPU 版本。**
CPU 的次表面散射（SSS）隨機漫步結束時，光線停在離邊界 1e-6 的地方。但 CPU 的多邊形求交會丟掉距離小於等於 1e-6 的交點。
結果大約一半的光線會直接穿過出口那一面，之後一路被當成還在材質裡計算吸收，亮度被吃掉。

- **影響範圍：** 只影響有 SSS 材質、而且由多邊形（四邊形以上）組成的網格，例如 `cube.obj`。球和三角形網格不受影響。
- **嚴重程度：** 受影響的網格，原 CPU 比正確結果暗 1.14–2.15 倍。CPU 產生的參考圖 `ref.xyz`、`ref2.xyz` 也帶著這個錯，現在拿 GPU 跟參考圖比，GPU 會被錯誤扣分。
- **確認方式：**
  - 改一行程式碼的 CPU，以及完全不改程式、只把四邊形切成三角形的 CPU，兩種做法都讓 CPU 跟 GPU 一致（差距 2.4% 以內）。
  - example、scattering 場景的所有受影響網格也都對上了。
- **建議：** 在 main 修正 `sampleSSS` 的退後距離，然後重新產生參考圖、重新量 CPU baseline。修法需要跟隊友確認。
- **修正狀態：** 分支 `fix/sss-polygon-backstep` 已用修法 A 修正（`src/render.c` 新增常數 `sssBackstep = 10 * error`）。交換測試、example、scattering 場景的輸出，跟本報告驗證用的修正版完全相同；diffuse、geometry 場景的輸出跟原本的 main 完全相同。

## 症狀：GPU 移植後與 CPU 不一致

檢查 GPU 版本（GPUbaseline）的正確性時，發現有 SSS 網格的地方，GPU 和 CPU 對不上。
表格裡的數字都是兩個結果的比值，只能說明兩邊不一致，不能說明哪一邊對。

| 觀察 | 比較 | 比值 | 雜訊對照（同版本換種子） |
| --- | --- | --- | --- |
| scattering 場景整張圖平均 | GPU float ÷ CPU，256 spp | 約 1.06 | 1.0000 |
| scattering 場景整張圖平均 | GPU double ÷ CPU，256 spp | 1.0631 | 1.0000 |
| example 場景 aerogel 立方體區域 | GPU ÷ CPU 參考圖，64 spp | 1.146 | CPU ÷ 參考圖 1.009 |
| example 場景 aerogel 立方體區域 | 舊版 GPU（`9a66219`）÷ 參考圖，1024 spp | 1.132 | |

- 換成 double 精度，不一致的程度完全沒變，所以不是浮點精度的問題。
- example 場景整張圖的 relMAE 看起來正常（GPU 0.638，CPU 0.626），要看局部區域才看得出來。
- 沒有 SSS 材質的 diffuse、geometry 場景，GPU 和 CPU 的整張圖平均相差不到 0.5%。

## 根本原因

CPU 的 SSS 退後距離和多邊形求交門檻，用的是同一個常數 `error`（double 時為 1e-6），兩者剛好撞在一起。
以下程式碼都來自 `origin/main` `d68313b`。

`src/base.h`：

```c
#ifdef DOUBLE_AS_REAL
static const Real error = 1e-6;
```

`src/render.c` 的 `sampleSSS`：隨機漫步碰到邊界時，把光線放在邊界前 `error` 的位置，交回主迴圈。

```c
ray.start = vecAdd(ray.start, vecMultiply(boundaryDistance - error, ray.direction));
return (NextSimulationData){scalingFactor, ray};
```

`src/shapes.c` 裡，不同形狀丟掉「太近交點」的門檻不一樣：

| 形狀 | 函式 | 丟掉的交點 |
| --- | --- | --- |
| 三角形 | `detectTriangleCollide` | `t < 0` |
| 球 | `detectSphereCollide` | `t < 0` |
| 凸多邊形 | `detectConvexPolygonCollide` | `t <= error` |
| 多邊形 | `detectPolygonCollide` | `t <= error` |

`src/frame.c` 的 `newGroupFromFrame` 會把 `.obj` 裡超過 3 個頂點的面建成多邊形。`cube.obj` 的 6 個面都是四邊形。

出錯的過程：

1. 光線在立方體內做隨機漫步，走到邊界時，被放在離出口面 1e-6 的地方。
2. 主迴圈重新找交點，算出到出口面的距離 `t` 約等於 1e-6。受浮點捨入影響，`t` 大約有一半機率落在 1e-6 以下。
3. 落在以下時，多邊形求交判定沒打到，出口面被跳過。立方體是凸的，其他面都在後方，所以這條光線也不會打到立方體的其他面。
4. 光線沒有經過 Fresnel 反射或折射就離開立方體。材質的折射率約 1.5，本來大部分光線應該在內部反射回去，繼續散射。
5. 主迴圈的吸收係數 `extinctionFactor` 仍是立方體材質的值。光線飛往牆或光源的整段距離（數百單位）都按 Beer's law 計算吸收，亮度幾乎歸零。

吸收越強的材質損失越多，跟量到的順序一致：marble 約 2.1 倍、pinkMarble 約 1.9 倍、aerogel 約 1.25 倍（k = 1e-7，吸收很弱）。

GPU 沒有這個問題。`src/gpu_common.cuh`（GPUbaseline `7e5f237`）的退後距離 `GPU_SSS_BACKSTEP`，都大於求交門檻 `GPU_T_EPS`：

| 精度 | `GPU_SSS_BACKSTEP` | `GPU_T_EPS` |
| --- | --- | --- |
| float | 5e-4 | 1e-4 |
| double | 2e-6 | 1e-6 |

所以 GPU 一定打得到出口面。這也是換成 double 後，不一致的程度不變的原因。

## 驗證

修正 CPU 之後，所有受影響的網格在三個場景裡都跟 GPU 一致。剩下的兩處差異跟這個 bug 無關，見本節最後。

**做法：**

- 在暫存目錄複製一份 CPU，只把 `sampleSSS` 的 `boundaryDistance - error` 改成 `boundaryDistance - 10 * error`。
- 另外做一個完全不改程式碼的對照：把 `cube.obj` 的四邊形切成三角形，用原 CPU 渲染。CPU 的三角形求交本來就不會漏掉出口面。

**交換測試場景**：三種 SSS 材質各做成一顆球和一個立方體，粗糙度都設成 0.4，256 spp，種子 7 / 8。

| 物體 | 修正版 ÷ 原 CPU | 原 CPU 三角形 ÷ 原 CPU 四邊形 | GPU ÷ 修正版 | GPU ÷ 原 CPU 三角形 | 雜訊（修正版換種子） |
| --- | --- | --- | --- | --- | --- |
| 立方體、marble | 2.10 / 2.15 | 2.10 / 2.15 | 0.993 / 0.976 | 0.993 / 0.977 | 0.985 |
| 立方體、pinkMarble | 1.88 / 1.90 | 1.88 / 1.90 | 1.008 / 0.998 | 1.008 / 0.998 | 0.990 |
| 立方體、aerogel | 1.24 / 1.23 | 1.24 / 1.23 | 0.997 / 1.010 | 0.997 / 1.010 | 0.998 |
| 球（三種材質） | 1.01–1.03 | 1.01–1.03 | 0.961–1.015 | 0.961–1.015 | 0.996–1.013 |
| 整張圖 | 1.093 / 1.096 | 1.093 / 1.096 | 0.998 / 0.999 | 0.998 / 0.999 | 1.000 |

修正版和三角形版本的兩欄數字一樣。原因是兩者用相同的種子，光線幾乎走同一條路，逐像素平均差異只有 5.7e-4 和 2.7e-8。
這只說明兩種修法在每條光線上等價。獨立的證據是跟 GPU 的比較，因為 GPU 用的是另一套隨機數產生器。

**專案場景**（256 spp，種子 7 / 8）：

| 場景 | 物體 | 修正版 ÷ 原 CPU | GPU ÷ 修正版 | 雜訊（修正版換種子） |
| --- | --- | --- | --- | --- |
| example | aerogel 立方體 | 1.14 / 1.15 | 1.001 / 1.000 | 0.992 |
| example | 整張圖平均 | 1.003 / 1.003 | 0.998 / 0.998 | 1.000 |
| scattering | marble 立方體 | 2.00 / 2.06 | 1.022 / 0.990 | 0.995 |
| scattering | 鑽石網格（marble） | 1.16 / 1.17 | 1.004 / 0.999 | 1.007 |
| scattering | aerogel 立方體 | 1.26 / 1.26 | 1.142 / 1.074 | 0.979 |
| scattering | 整張圖平均 | 1.05 / 1.05 | 1.010 / 1.007 | 0.999 |

example 場景裡，GPU 和修正版 CPU 之間的 relMAE 是 0.436 / 0.438，跟修正版自己換種子的 relMAE（0.436）一樣。這表示兩者的差異只剩雜訊。

**剩下的兩處差異（跟這個 bug 無關）：**

- **scattering 場景的 aerogel 立方體，底面跟地板重疊。**
  - 立方體中心 y = 220、scale 60、只繞 Y 軸轉，所以底面剛好在 y = 160，也就是地板的高度。
  - 在 1024 spp 下，立方體底部附近有幾個 30×30 的區塊，GPU 比修正版 CPU 亮 2.2–2.9 倍。
  - 把立方體上移 1 個單位（y = 221）之後，這些區塊就消失了。所有區塊差距的 95% 分位數從 0.08–0.11 降到 0.05–0.07（雜訊是 0.045），整張圖平均變成 0.998 / 0.997。
  - 兩個面重疊時，CPU 和 GPU 的結果都會變，而且方向相反。所以這是場景本身的問題，兩邊都談不上對錯。建議修改 `scenes/scattering.txt`，不要讓兩個面重疊。
- **pinkMarble 小球在 GPU 上偏暗。** GPU ÷ 修正版 CPU 的比值如下。原因是 GPU float 版的容許誤差太小，詳見 [GPU_FLOAT_EPSILON_BUG.md](GPU_FLOAT_EPSILON_BUG.md)：

  | 場景 | 球的半徑 | spp | GPU ÷ 修正版 CPU | 雜訊 |
  | --- | --- | --- | --- | --- |
  | scattering（aerogel 立方體上移版） | 50 | 1024 | 0.941 / 0.946 | 1.002 |
  | 交換測試 | 60 | 256 | 0.961 / 0.971 | 0.996 |
  | example | 72 | 256 | 0.983 / 0.990 | 1.005 |
  | scattering | 110 | 1024 | 1.002 / 1.000 | 1.001 |

## 影響

專案的兩個 SSS 場景都受影響，參考圖和 CPU baseline 也要跟著重做。

受影響的物體（修正版 CPU ÷ 原 CPU，256 spp，種子 7 / 8）：

| 場景 | 物體 | 材質 | 修正版 ÷ 原 CPU | 整張圖平均 |
| --- | --- | --- | --- | --- |
| scattering | 立方體（`cube.obj`） | marble | 2.00 / 2.06 | 1.05 / 1.05 |
| scattering | 立方體（`cube.obj`） | aerogel | 1.26 / 1.26 | |
| scattering | 鑽石網格（`diamond.obj`） | marble | 1.16 / 1.17 | |
| example | 立方體（`cube.obj`） | aerogel | 1.14 / 1.15 | 1.003 / 1.003 |

- **參考圖：** `sppSweep/ref.xyz`、`ref2.xyz` 是 2026-11-18 用 CPU 產生的，各 4096 spp，只有 example 場景。它們在 aerogel 立方體那一區偏暗約 14%，拿 GPU 跟它比，GPU 會被錯誤扣分。
- **CPU baseline 時間：** 修正後，光線在網格內會多走幾步。
  - 交換測試 256 spp 從約 8.1 秒變成約 8.5 秒。這只各量了一次，還需要正式重量。
  - example 場景修正前後都是約 38 秒。
- **不受影響：** 球、三角形網格、沒有 SSS 材質的物體，以及 diffuse、geometry 兩個場景。

引入時間（用 `git log -S` 查，都是 seaofvoices 的 autogit commit）：

| 日期 | commit | 改動 |
| --- | --- | --- |
| 2026-08-26 | `fa4e8a9` | `.obj` 的四邊形面從凸多邊形改成多邊形。兩者門檻相同，不影響這個 bug |
| 2026-08-26 | `c292621` 等 | 內建場景加入 aerogel 材質 |
| 2026-08-24 | `69bc7d6` | `sampleSSS` 改成停在 `boundaryDistance - error`，bug 從這裡開始 |
| 2026-08-03 | `99b593c` | 多邊形求交加入 `t <= error` |

## 為什麼之前沒發現

只有 CPU 版本時，沒有獨立的實作可以對照。GPU 版本是第一個獨立寫出來的實作，兩邊一比才看出來。

- **CPU 拿自己當標準。** 參考圖是 CPU 算的。「1 個和 20 個執行緒結果相同」「重構前後完全相同」也都是 CPU 跟 CPU 比。這些檢查只抓得到改動造成的變化，抓不到一開始就錯的 bug。
- **沒有明顯的破綻。** 不會出現 NaN、黑點、亮點，程式也不會當機。只是大理石立方體比應有的暗，看起來像材質比較吸光。
- **兩段程式各自看都合理。** 停在邊界前 `error`、丟掉 `t <= error`，都像正常的防呆寫法。問題只在兩者剛好用了同一個常數。
- **影響的面積小。** 只有 SSS 材質的多邊形網格出錯。example 場景整張圖平均只差 0.3%，混在雜訊裡。

之後的預防方式：

- **用兩種表示法算同一個東西，結果應該相同。** 例如四邊形與三角形的立方體、球與網格、兩種精度、CPU 與 GPU。這次的交換測試和三角形檢查就是這樣找到問題的。
- **除了整張圖的 relMAE，也要看各物體所在的區域。**
- **兩個門檻要分開設定。** 退後距離要明顯大於任何求交函式的最小距離，並在程式碼旁註明兩者的關係。

## 建議的修法

建議在 main 只改 `sampleSSS` 退後距離這一行，影響最小，驗證實驗用的也是這個改法。最後用哪一種，需要跟隊友確認。

| 修法 | 改動 | 影響範圍 |
| --- | --- | --- |
| A（建議）：加大退後距離 | `src/render.c` 一行：`boundaryDistance - error` 改成 `boundaryDistance - 10 * error` | 只影響 SSS 漫步結束的位置 |
| B：多邊形門檻改成跟三角形一樣，只丟 `t < 0` | `src/shapes.c` 兩個函式 | 所有用到多邊形的光線（地板、牆、網格）都受影響，要重新驗證所有場景 |

修完之後的待辦：

- [ ] 跟隊友確認修法（`fix/sss-polygon-backstep` 已先用修法 A 修正）
- [ ] 重新產生參考圖（`ref.xyz`、`ref2.xyz`），並替 scattering 場景也產生一份
- [ ] 重新量 CPU baseline 的時間（封存 CPU 版本的 tag 要指向修正後的 commit）
- [ ] GPUbaseline merge 修正後的 main（GPU 程式本身不用改）
- [ ] 修改 `scenes/scattering.txt`，讓 aerogel 立方體不要跟地板重疊（例如中心改成 y = 221），再重新產生這個場景的參考圖
- [ ] 修正 GPU float 版容許誤差太小、SSS 小球偏暗的問題（見 [GPU_FLOAT_EPSILON_BUG.md](GPU_FLOAT_EPSILON_BUG.md)）

## 附錄：環境、量測方法與重現步驟

| 項目 | 版本 |
| --- | --- |
| 原 CPU | `origin/main` `d68313b`，gcc，`-O2 -flto -DDOUBLE_AS_REAL` |
| 修正版 CPU | 同上，只改 `src/render.c` 一行（`error` 改成 `10 * error`） |
| GPU | `origin/GPUbaseline` `7e5f237`，float，`CUDA_ARCH=sm_121`；double 版加 `GPU_DOUBLE=1` |
| 場景檔 | `origin/scene-file` 的 `scenes/*.txt`，加上下方的交換測試場景 |
| 機器 | NVIDIA GB10，aarch64 20 核心，CUDA 13.0；CPU 一律用 20 執行緒 |

量測方法：

- 輸出 `.xyz`（每個像素的 XYZ，float64），直接比數值，不看 PNG。
- **區域亮度比**：用相機投影算出物體在畫面上的位置，只取物體中心 60% 的方框，比較 Y 通道的平均。
- **區塊比較**：把畫面切成 30×30 像素的區塊，比較每個區塊的平均亮度。太暗的區塊（低於整張圖平均的 2%）不算。
- **雜訊對照**：同一個版本換種子（7 和 8，或 11 和 12）互相比。偏差要明顯超過這個比值離 1 的距離才算數。

交換測試場景（`swap.txt`）。三角形版本把 `cube.obj` 的每個四邊形 `f a b c d` 拆成 `f a b c` 和 `f a c d`：

```
pathtracer-scene 1
resolution 720 480
camera 144 576 172.79999999999998 460.79999999999995 -160 720

material air      air
material white    whitePlastic
material marble   marble
material pink     pinkMarble
material aerogel  aerogel

interface groundI   white   air roughness=1
interface marbleI   marble  air roughness=0.4
interface pinkI     pink    air roughness=0.4
interface aerogelI  aerogel air roughness=0.4

convex  groundI   1440 160 240    1440 160 -480   -720 160 -480   -720 160 240    # floor
convex  groundI   1440 160 -480   1440 720 -480   -720 720 -480   -720 160 -480   # back wall

sphere  marbleI   180 240 -336  60
sphere  pinkI     360 240 -336  60
sphere  aerogelI  540 240 -336  60

mesh    marbleI   src/static/cube.obj  scale=50  rotate=0,30,0  at=180,405.6,-336
mesh    pinkI     src/static/cube.obj  scale=50  rotate=0,30,0  at=360,405.6,-336
mesh    aerogelI  src/static/cube.obj  scale=50  rotate=0,30,0  at=540,405.6,-336

light   0   480 -192  72   blackbody=2800
light   360 240 -462  18   blackbody=5500
light   720 480 -192  72   blackbody=9500
light   0   480 0     180  blackbody=5500
```

重現指令（在專案根目錄）：

```bash
# CPU（main）；修正版要先改 src/render.c sampleSSS 那一行
./bin/pathTracing --bench --scene swap.txt --spp 256 --threads 20 --seed 7 --out-xyz cpu7.xyz
# GPU（GPUbaseline）
./bin/pathTracing --bench --scene swap.txt --spp 256 --seed 7 --out-xyz gpu7.xyz
```
