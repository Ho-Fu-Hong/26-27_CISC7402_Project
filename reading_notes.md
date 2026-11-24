# 三篇精讀筆記

提案的核心論文共 5 篇：

- **隊友已讀：** SAG、Diffusion Probe
- **新增精讀：** Probe-Select、Aithal et al.、Biroli et al.

其餘引用只有 DDPM、CFG、Efron（Tweedie's formula）、ImageReward 這幾個標準背景文獻。

這份筆記由 Claude 讀完 arXiv 全文後整理（2026-10-24）。每一節都標了節號、表號，方便隊友回原文核對。**提案交出前，每篇至少要有一位隊友看過「我們要小心的地方」和「提案用到的句子」兩段，並回原文確認。**

## 為什麼選這三篇

| 論文 | 在我們專案裡扮演的角色 |
|---|---|
| Guo et al. 2026（Probe-Select） | 指引 [4]，是直接的對手。也是我們「監督式 probe 上限」和「可預測度隨 t 變化」的參照 |
| Aithal et al. 2024 | 「模型自己知道」的證據，也就是 x̂₀ 不穩定 = 壞圖。他們的高斯混合和 MNIST 設定正好就是我們的設定 (i)(ii) |
| Biroli et al. 2024 | 理論部分。speciation time 告訴我們「最早什麼時候能預測」，cloning 方法給出預測能力的上限 |

## ⚠️ 先搞清楚：三篇的時間方向不一樣

| 來源 | t 的方向 | 範例怎麼讀 |
|---|---|---|
| Probe-Select | **t=0 是純雜訊，t=1 是乾淨圖**（跟一般寫法相反） | 「t=0.2」= 反向過程走了 20% |
| Aithal et al. | DDPM 標準：t=T 是雜訊，t=0 是乾淨圖 | 「steps 850→700 of 1000」= 反向過程走了 15–30% |
| Biroli et al. | OU 過程，t 從 forward 起點算起，t 大 = 雜訊 | 跟 DDPM 的換算：t = −½ log ᾱ（附錄 D.2, Eq. 59） |
| **我們的提案** | DDPM 標準，x_t = α_t x₀ + σ_t ε，t 大 = 雜訊 | speciation step 就是 **ᾱ_t = 1/Λ** 的那一步 |

---

## 1. Guo, Wei, Jing — Toward Early Quality Assessment of T2I Diffusion Models（CVPR 2026）

**一句話：** 在去噪走到 20% 時，從 denoiser 中間層的特徵訓練一個 probe，預測最終圖的評分器分數，再用它提早淘汰不好的 seed。

**方法（§3、附錄 §7）**
- 取一個 block 的特徵 h_t：SD2 用 Up-3，SD3.5-M 用 block 20，SD3.5-L 用 block 28。
- 特徵先 resize 到 48×48，再沿 channel 方向做 PCA，保留 48 維。
- 接一個小型、有時間條件的 ResNet＋attention 編碼器，最後是 MLP 輸出 [0,1] 的分數。
- 損失函數 = listwise ranking loss（Eq. 5）＋ λ·InfoNCE 文字對齊 loss（Eq. 6），λ=10。
- 每一種評分器各訓練一個 probe，總共 8 種：CLIPScore、PickScore、AeS、BLIP-ITC、BLIP-ITM、ImageReward、HPSv2.0、HPSv2.1。
- 資料：每個模型用 10 萬條 MS-COCO caption × 5 個 seed，共 50 萬條軌跡。訓練用 4×A100。

**關鍵數字**
- **Table 1（t=0.2 的 Spearman）：** ImageReward 和 BLIP-ITM 是 0.98–0.99。CLIPScore 和 HPS 是 0.64–0.82。
- **Table 4（SD3-L 更早的時間點）：** ImageReward 在 t=0.05 是 0.29，t=0.10 是 0.78，t=0.15 是 0.92，t=0.20 是 0.99。中間有一個明顯的「轉折」。
- **Table 2（5 個 seed 選 1 個）：** SD2 的 ImageReward 從 0.49（5 個平均）升到 1.59。成本比 = η + (1−η)K/N = 0.2 + 0.8×1/5 = 0.36（Eq. 8）。
- **§8.5：** 把 t=0.2 時的 x̂₀ 解碼成圖，直接用 BLIP-ITM 打分，Spearman 只有 0.52。
- **Table 7：** 拿掉文字對齊 loss（λ=0）後，Spearman 從 0.99 掉到 0.66。

**我們要小心的地方（批判）**
1. **0.99 可能不是「分辨 seed」的能力。** 論文沒說 Spearman 是在同一個 prompt 的 5 個 seed 之間算，還是把所有 prompt 混在一起算。如果是混在一起算，「prompt 本身好不好畫」就會撐高相關係數。λ=0 時掉到 0.66，也顯示 probe 很依賴文字資訊。→ 所以我們的提案要在**同一個條件內**算 AUC。
2. **Table 1 裡 t=0.2 和 t=0.3 的數字每一格都一模一樣。** 論文說這代表「很穩定」，但也可能是表格複製錯誤。簡報時可以提一下，不要直接當真。
3. **沒有報告「oracle best-of-5」**（全部生成完再用評分器挑最好的那張），所以看不出 1.59 離上限還有多遠。→ 我們的提案有加 oracle。
4. 「省 64%」是用公式估出來的，不是實際量到的時間。

**提案用到的句子：** 第 2 節的 0.49 → 1.59、36% 成本。第 3 節的 20%、每個評分器一個 probe、0.98–0.99 vs 0.64–0.82、0.29 @5%、0.99 → 0.66、是否混算 prompt。第 5 節的「5% 到 20% 之間跳升」。

**簡報可能被問：** 「你們的 probe 跟它有什麼不同？」→ 我們不追求做出最強的 probe，而是比較免訓練訊號和 probe 之間的差距，並且在同一條件內評估。

---

## 2. Aithal, Maini, Lipton, Kolter — Understanding Hallucinations in Diffusion Models through Mode Interpolation（NeurIPS 2024）

**一句話：** diffusion 會在相鄰的 mode 之間「插值」，生成資料分布以外的樣本（hallucination）。這種樣本的 x̂₀ 在反向過程中會晃動，用這個晃動的變異度就能抓出它們。

**為什麼會發生（§4.3）**
- 真正的 score 在兩個 mode 之間是「階梯函數」一樣的急跳。神經網路學到的是一個平滑版本，所以 x̂₀ 也變成平滑的階梯，兩個 mode 之間出現一塊「不確定區」，樣本就可能落在那裡。
- **改用真實 score 取樣時完全沒有 mode interpolation。** 這代表壞圖是模型自己學出來的誤差造成的，正好對應我們題目的「its own bad generations」。

**設定（§4、附錄 A）**
- **1D 高斯混合：** μ = 1, 2, 3，σ = 0.05，訓練資料 5 萬點，T = 1000。
- **2D 高斯：** 25 個 mode 排成方格，訓練資料 10 萬點。插值只發生在**最近的** mode 之間（Fig. 3 把方格轉成菱形後就看得出來）。
- **Simple Shapes：** 三欄，每欄放三角形、正方形或五邊形。壞圖 = 同一種形狀出現兩次。
- **Hands：** 手的照片。壞圖 = 手指多了或少了，由人工標註 128 張。
- **MNIST（§6）：** class-conditional DDPM + CFG，T = 500，U-Net 256。**跟我們的設定 (ii) 幾乎一樣**，程式碼也公開（locuslab/diffusion-model-hallucination）。

**偵測指標（§5.2, Eq. 4）**
- Hal(x) = x̂₀ 在 [T₁, T₂] 這段步數內的變異數（逐維計算後再平均）。
- **窗口是每個資料集手動挑的：**
  - 1D：最後 15 步
  - 2D：最後 20 步（但附錄 A.1 寫 t=0 到 8，前後不一致）
  - Shapes：850 → 700（共 1000 步）
  - MNIST：150 → 100（共 500 步），而且是事後算的：把最終圖重新加雜訊再預測 x̂₀
- **結果：**
  - 1D：擋掉 95%，保留 98%
  - 2D：擋掉 96%，保留 95%
  - Shapes：擋掉 95%，保留 95%
  - Hands：擋掉 80%，保留 81%
  - 摘要寫的「95% / 96%」是合併後的說法。
- **附錄 B 限制：** 作者自己說「the selection of the right timesteps is key」。→ 我們的「可預測度曲線」就是把所有 t 都掃一遍，正好處理這個限制。

**我們要小心的地方**
1. **訊號出現的時間不是固定的。** 在低維高斯上它出現在最後幾步，在 Shapes 上出現在前段（15–30%），在 MNIST 上用的是後段。我之前跟你們說「只出現在最後幾步」是錯的，已在提案中改正。
2. 他們的 MNIST 實驗沒有逐張標記「壞圖」，只看 FID 的變化。所以「用分類器判斷類別錯或信心低」是我們自己定義的。
3. Hands 實驗只有 128 張人工標註，樣本小。

**提案用到的句子：** 第 3 節的 mode interpolation 原因、真實 score 沒有插值、95–96% / 95–98%、80% / 81%、各資料集的窗口、窗口選擇是關鍵。第 4 節的訊號 (1) 和設定 (i)(ii)。第 5 節的「Shapes 實驗中提早就有訊號」。

**簡報可能被問：** 「x̂₀ 晃動跟品質差有什麼關係？」→ 晃動代表軌跡卡在兩個 mode 之間的不確定區，最後就會落在分布外。這可以直接在高斯混合上用真實 score 對照驗證。

---

## 3. Biroli, Bonnaire, de Bortoli, Mézard — Dynamical Regimes of Diffusion Models（Nature Communications 2024）

**一句話：** 在高維、資料量大、用精確經驗 score 的假設下，反向過程分成三個階段：純雜訊 → **speciation**（決定類別）→ **collapse**（記住某一個訓練樣本）。兩個轉換時間都可以從資料本身算出來。

**設定：** OU 過程 dx = −x dt + dB，Δ_t = 1 − e^{−2t}（Eq. 1–2）。假設資料有兩個類別，反映在共變異矩陣有一個很大的特徵值 Λ。

**Speciation（Eq. 4、Eq. 11）**
- 把雜訊後資料的共變異寫成 C(t) = C₀e^{−2t} + Δ_t I。沿著主成分方向，類別之間的差異是 Λe^{−2t}，雜訊是 Δ_t。兩者一樣大時，就分不出軌跡屬於哪一類。
- 他們定義 **Λ e^{−2 t_S} = 1**，也就是 **t_S = ½ log Λ**。換成 DDPM 寫法（附錄 D.2, Eq. 59：t = −½ log ᾱ）就是 **ᾱ = 1/Λ**。
- **Cloning（Eq. 6、Fig. 2、Fig. 4）：** 從同一個 y(t) 複製兩條軌跡，各自用獨立的雜訊跑到底。φ(t) = 兩條最後落在同一類的機率，會從 1/2（t 很大時）升到 1（t 很小時）。數值上把 φ = 0.775 的時間點定為 t_S。
- **一維化的直觀理解（Eq. 7–8）：** 沿著 m 方向的投影 q 在位能 V(q,t) = ½q² − 2μ̃² log cosh(q e^{−t}√d) 裡移動。t > t_S 時是單一個井，t < t_S 時變成雙井，軌跡被迫選邊。這就是對稱性破缺。

**實驗（Table 1、附錄 D.2）**
- MNIST 只取 0 和 7 兩類，n = 10,000，補零到 32×32，所以 d = 1024。算出 Λ = 7.66，t_S = 1.02。
- 也做了 CIFAR、ImageNet16/32、LSUN，用 ResNet-18 判斷生成圖的類別。
- 時間軸用 t_S 縮放後，各資料集的 φ(t) 曲線形狀很接近。

**Collapse（Eq. 5、Eq. 10）：** 由 excess entropy 決定 t_C。在 Gaussian mixture 裡 t_C = ½ log(1 + σ²/(n^{2/d} − 1))。要避免記住訓練資料，資料量必須隨維度呈指數成長（curse of dimensionality）。**這部分跟我們的題目關係不大，可以略讀。**

**我們要小心的地方**
1. 理論假設是「精確的經驗 score」。實際訓練出的網路是平滑過的，而這種平滑正是 Aithal 說的壞圖來源。所以理論成立的條件和壞圖發生的條件之間有落差。這是一個好的討論點，但也代表 speciation 不一定能直接預測壞圖出現的時間。
2. 主要分析只處理兩個類別。MNIST 有 10 類，會有好幾個大的特徵值，可能出現分層的 speciation。**建議先用 0 和 7 兩類重現論文結果，再擴展到 10 類。**
3. Λ 的大小取決於資料怎麼縮放（[0,1] 還是 [−1,1]），計算時要跟模型訓練資料的前處理一致。另外論文的 Fig. 6 寫「one and eight」，但附錄寫的是「zero and seven」，兩處不一致。
4. 用確定性的 sampler（DDIM）時，x_t 已經完全決定結果，cloning 就失去意義。所以**我們必須用隨機 sampler**，提案已經寫進去。

**提案用到的句子：** 第 1 節 RQ2、第 2 節「dynamical regimes」、第 3 節 t_S = ½ log Λ 和 cloning、第 4 節的上限估計（cloning）和 ᾱ_t = 1/Λ、第 5 節第 (1) 點。

**簡報可能被問：** 「speciation 跟品質有什麼關係？」→ 類別在 t_S 附近才被決定，所以「生成成錯誤類別」這種失敗不可能在 t_S 之前被預測到。cloning 可以直接量出每個時間點「最多能預測到什麼程度」。

---

## 隊友已讀的兩篇：請確認提案的描述正確

| 論文 | 提案第 3 節的描述 | 請確認 |
|---|---|---|
| Huang et al. 2026（Diffusion Probe） | 小型 CNN 吃第 5 步（共 25 步）的 cross-attention maps，預測 ImageReward；Pearson > 0.7、AUC-ROC > 0.9；cross-attention 比 self-attention 好；用於 seed selection 和 prompt rewriting | 數字和步數對不對？**它的相關係數也是混合所有 prompt 一起算的嗎？**（我們批評 Probe-Select 的那一點是否也適用） |
| Hong et al. 2023（SAG） | 把模型自己 self-attention 選出的區域模糊化，用兩者的差引導取樣，不需要訓練 | 描述是否準確 |

## 建議分工（今晚）

- **隊友 A：** Probe-Select §3、§5、Table 1/2/4/7，以及上面的「批判」1–3 點。
- **隊友 B：** Aithal §4.3、§5，附錄 A、B。
- **隊友 C：** Biroli 的「Main Results」、Gaussian mixture 的 speciation 部分，以及附錄 D.2。
- **全體：** 確認 Diffusion Probe 的相關係數是不是混合所有 prompt 算的。
