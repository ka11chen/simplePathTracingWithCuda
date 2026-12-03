# CPU 與 GPU 共用的參考測資

截至 2026-12-03，`CPU-baseline`（`6211484`）和 `GPUbaseline`（`a01b554`）的 `references/` 共有 **12 個逐位元相同的 `.xyz` 檔**。兩邊每個檔案的 Git blob ID 都相同，`info.txt` 與 `runs.txt` 也相同。CPU 分支工作目錄的這 12 個檔案也通過 GPU 分支 `references/sha256.txt` 的校驗。

## 參考圖設定

- 每個場景有 `<場景>_s999.xyz` 和 `<場景>_s1000.xyz` 兩張線性 XYZ 圖，各 **4096 spp**，最大路徑深度 32。逐像素平均兩張圖，得到等效 8192 spp 的參考圖。
- 2026-12-02 22:57（UTC+8）在 `ws1` 開始由 CPU 以 30 執行緒產生。產生時的 HEAD 是修正 NEE 能量問題的 `8fab37e`，執行檔 `./bin/pathTracing` 的 SHA-256 前綴是 `96bc4b40ee3089f7`。產生紀錄標記 `git dirty: YES`，只靠 commit 無法還原當時的工作目錄。

| 場景 | 解析度 |
| --- | --- |
| `01` | 600 × 400 |
| `diffuse`、`example`、`geometry`、`scattering` | 720 × 480 |
| `mac_desktop` | 960 × 600 |

原始設定和每次渲染的紀錄見 [info.txt](../../references/info.txt) 與 [runs.txt](../../references/runs.txt)。重新產生時可用 CPU 分支根目錄的 [makeRefs.sh](../../makeRefs.sh)，並明確設定 `SCENES="01 diffuse scattering example geometry mac_desktop"`，因為腳本預設只跑前五個場景。

```
sha256sum *.xyz
ca4653137be463537966d62087e8a9b10fd812ab7a56d5edd4e2de8de0bd0dbb  01_s1000.xyz
3464b8d5d5312186a52750a85989104af73db373ec5bf9485b7b5fa3cd4eeea4  01_s999.xyz
70cf8e419cd422d22b8415ab8208d9a9591aa24336243efb986c5c8e8dfc464c  diffuse_s1000.xyz
fe1272b673640f8f4ec4ae0dc779157c04bdb470954098fb6c8e466f0b4c4482  diffuse_s999.xyz
be0f819f84ab6f2a2851ab3400a901527eb275f0772ccdbc885aa8192aceb9c2  example_s1000.xyz
54a89f3a14992e2e5028ce452bdf3efc9888da963ad280273ee0b6644e4fd353  example_s999.xyz
bdfae8aeea732f58b49608dc0a467f188d1eb9c36f7c84e8913fe17055c4bc73  geometry_s1000.xyz
cdb05baef03c8b3399ace451ea51803a273c61ab68e3a87d3c75c60b8a90f555  geometry_s999.xyz
7dae0b3e38bb87aeb9bd2bbc25438691c86c284961f0074d6e7679da29bea50e  mac_desktop_s1000.xyz
97f8a0a9523e9dcd442bc1389c6cb36db210a8b6647bcbc3957e83091c1526c6  mac_desktop_s999.xyz
43ee75d18181740fdbffb464c307f50707b674b39ce8b5b249568c0ed186bb46  scattering_s1000.xyz
c55aba1d7664921e65acf9d6a3e4548792b8cd74f7f3c201eea7f1a43641bd5e  scattering_s999.xyz
```