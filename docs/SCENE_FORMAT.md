# 場景檔格式 v2

場景檔使用 UTF-8 純文字，描述解析度、相機、材質、物體表面介面、幾何與光源。完整範例見 [scenes/example.txt](../scenes/example.txt)。從專案根目錄執行下列指令即可載入。

```sh
./bin/pathTracing --bench --scene scenes/example.txt
```

執行參數與建置方式見 [效能量測指南](BENCHMARK.md)。

v2 向下相容 v1：現有以 `pathtracer-scene 1` 開頭的場景檔無需修改即可直接載入；自定義材質與自定義光源語法則需使用 `pathtracer-scene 2`。

## 檔案結構

第一個有效行必須是 `pathtracer-scene 1` 或 `pathtracer-scene 2`。此後每個資料行以指令名稱開頭，欄位用空白或 Tab 分隔。空行和從 `#` 到行尾的註解會被忽略。

位置參數按表中的順序填寫，選用參數以 `key=value` 放在位置參數之後。座標點寫為 `x y z`，具名向量寫為 `x,y,z`，逗號兩側不留空白。實數支援小數、負數和科學記號。材質與介面名稱使用英數字和底線，區分大小寫，須先定義再引用。相對路徑以專案根目錄為準，路徑中不得含空白。

| 項目 | 次數 | 語法 |
| --- | --- | --- |
| 版本 | 一次，位於第一個有效行 | `pathtracer-scene <1\|2>` |
| 解析度 | 一次 | `resolution <width> <height>` |
| 相機 | 一次 | `camera <startX> <endX> <startY> <endY> <z> <depth>` |
| 內建材質 | 任意 | `material <name> <preset> [concentration=<c>]` |
| 自定義材質（v2） | 任意 | `material <name> <type> <key>=<value> ...` |
| 表面介面 | 任意 | `interface <name> <inside> <outside> roughness=<r>` |
| 球形物體 | 任意 | `sphere <interface> <cx> <cy> <cz> <radius>` |
| 三角形 | 任意 | `triangle <interface> <p1> <p2> <p3>` |
| 凸多邊形 | 任意 | `convex <interface> <p1> <p2> <p3> ...` |
| 一般多邊形 | 任意 | `polygon <interface> <p1> <p2> <p3> ...` |
| OBJ 網格 | 任意 | `mesh <interface> <path> [scale=<s>] [rotate=<rx>,<ry>,<rz>] [at=<x>,<y>,<z>]` |
| 球形光源 | 至少一次 | `light <cx> <cy> <cz> <radius> <blackbody=<T>\|spectrum=<spectrum>> [scale=<k>]` |

`<p1>` 等表示各由三個座標值組成的點，方括號表示選用參數。物體與光源以檔案中的出現順序建立。固定種子重現渲染時，應保留兩者各自的順序。

## 座標與相機

場景使用右手座標系，`+X` 向右、`+Y` 向上、`+Z` 朝向觀察者。每個場景座標單位是 0.1 mm。多邊形從正面看時頂點為逆時針，法線指向正面。球的法線朝外。

`resolution` 依序指定影像寬、高（像素），兩者皆為正整數。`camera` 的前四個參數指定成像平面的 X、Y 範圍，第五個參數是平面的 `z`。針孔的 X、Y 座標位於平面中央，Z 座標為 `z + depth`。每軸的起、終值須不同，`depth` 須非零。影像和成像平面應使用相同長寬比。命令列的 `--width` 和 `--height` 可覆蓋影像解析度。

## 材質與表面介面

### 內建材質

`material` 可直接引用內建預設材質（v1 與 v2 皆適用）。各預設名稱區分大小寫。

| 類型 | 預設材質 |
| --- | --- |
| 透明 | `air`、`glass`、`diamond`、`sapphire` |
| 不透明 | `whitePlastic` |
| 金屬 | `gold`、`silver`、`copper`、`iron` |
| 次表面散射 | `marble`、`pinkMarble`、`aerogel` |

`sapphire` 須指定 `concentration`，例如 `material gem sapphire concentration=5e-3`。濃度會影響藍色深淺。

### 自定義材質（v2）

在 `pathtracer-scene 2` 中，`material <name> <type> ...` 支援四種自定義材質類型，對應引擎內部的四種物理材質模型：

| 類型 `<type>` | 必填參數 | 選用參數（預設值） | 說明 |
| --- | --- | --- | --- |
| `opaque` | `color=<spectrum>` | `n=<spectrum>` (`1.5`)、`k=<spectrum>` (`0`) | 不透明介電質；鏡面反射加漫射底色 |
| `transparent` | `n=<spectrum>` | `k=<spectrum>` (`0`) | 透明介電質；折射並在內部依 Beer 定律吸收 |
| `metal` | `n=<spectrum>`、`k=<spectrum>` | 無 | 金屬；僅做複數折射率菲涅耳反射 |
| `scattering` | `n=<spectrum>`、`sigma_s=<spectrum>` | `k=<spectrum>` (`0`)、`phase=<phase>` (`isotropic`) | 次表面散射介電質；在內部進行隨機走動 |

各光譜參數的值域限制如下：

- `n`：折射率實部，須大於 0。
- `k`：消光係數（折射率虛部），須大於等於 0。吸收係數為 $\sigma_a(\lambda) = \frac{4\pi k}{\lambda}\times 10^5$（單位 $\text{0.1 mm}^{-1}$）。
- `color`：漫射反射率，範圍為 0 至 1。
- `sigma_s`：散射係數（單位 $\text{0.1 mm}^{-1}$），須大於等於 0。

### 光譜值 `<spectrum>` 語法

光譜參數不得含空白，支援以下寫法（渲染器採樣波長範圍為 390–790 nm）：

| 形式 | 語法 | 適用參數 | 說明 |
| --- | --- | --- | --- |
| 常數 | `<v>` | 全部 | 全波長使用同一實數值，例如 `n=1.5`、`k=6e-6` |
| 分段線性 | `<λ1>:<v1>,<λ2>:<v2>[,...]` | 全部 | 至少 2 組「波長（nm）:數值」，波長須嚴格遞增；區間內線性內插，超出端點時夾限於端點值 |
| 外部 CSV 檔 | `file:<path>` | 全部 | 讀取 `wavelength,value` 兩欄 CSV（相對於專案根目錄）。可省略或保留首行資料筆數（直接相容 `src/static/*.csv`），空白行與 `#` 註解會被忽略；若最大波長小於 20，自動視為微米（µm）並乘以 1000 轉成奈米（nm） |
| RGB 快捷色 | `rgb:<r>,<g>,<b>` | `color`、光源 `spectrum` | 線性 RGB 分量，各值介於 0 至 1，載入時以 Smits 基底轉換為平滑光譜 |
| 瑞立散射律 | `rayleigh:<sigma550>` | 僅 `sigma_s` | 計算 $\sigma_s(\lambda) = \sigma_{550} \cdot (550 / \lambda)^4$，$\sigma_{550} \ge 0$ |

### 散射相函數 `<phase>` 語法

`scattering` 的 `phase` 參數決定體積散射的方向分布：

- `isotropic`：等向性散射（預設值，等價於 `hg:0`）。
- `hg:<g>`：Henyey-Greenstein 相函數，非對稱參數 `g` 須滿足 $-1 < g < 1$（正值偏向向前散射，負值偏向背向散射）。
- `rayleigh`：瑞立散射相函數。

### 自定義材質範例

```text
pathtracer-scene 2

material air        air
material cobalt     opaque      color=rgb:0.12,0.28,0.72
material crimson    opaque      n=1.5 color=400:0.05,600:0.05,650:0.425,700:0.8
material greenGlass transparent n=1.52 k=400:8e-6,520:5e-7,650:8e-6
material customGold metal       n=file:src/static/au_n.csv k=file:src/static/au_k.csv
material jade       scattering  n=1.66 k=450:8e-6,530:1.5e-6,650:7e-6 sigma_s=0.25 phase=hg:0.85
material blueFog    scattering  n=1.01 k=1e-7 sigma_s=rayleigh:4e-3 phase=rayleigh
```

### 表面介面

`interface` 依序引用內側與外側的材質名稱，再指定 `roughness`。法線指向外側，另一面是內側。粗糙度範圍為 0 至 1，0 代表光滑表面。物體以介面名稱引用這組設定，多個物體可共用同一個介面。

## 幾何與光源

- `sphere` 指定球心和正半徑。`triangle` 指定三個頂點。`convex` 和 `polygon` 至少指定三個共面頂點，凹多邊形使用 `polygon`。
- `mesh` 以 OBJ 的 `v` 和 `f` 資料建立網格，整個網格使用同一個介面。頂點依序等比縮放、以度數繞 X、Y、Z 軸旋轉，最後平移。`scale` 預設為 1，`rotate` 與 `at` 預設為 `0,0,0`。
- `light` 指定球心、正半徑與光譜（`blackbody=<T>` 或 v2 的 `spectrum=<spectrum>` 二擇一），`scale` 為正數倍率（預設為 1）。
  - `blackbody=<T>`：色溫 `T`（K，須為正數），光譜在 555 nm 的強度為 `scale`。例如 `blackbody=2800` 是鎢絲燈，`blackbody=5500` 是日光。
  - `spectrum=<spectrum>`（v2）：自定義發光光譜，各波長強度為 `scale × S(λ)`（`S(λ) >= 0`），支援常數、分段線性、CSV `file:<path>` 與 `rgb:<r>,<g>,<b>`。例如 `light 0 100 -200 30 spectrum=rgb:0.2,0.5,1.0 scale=3`。
