# 專案規則（所有 agent 必讀）

## 語言與溝通
- 與使用者溝通一律使用繁體中文，術語保留英文。
- 每則回覆最後說明「做了什麼」和「建議下一步」。
- 程式碼、註解、commit message、log、寫入 repo 的文件（README.md、DECISIONS.md、docs/PROGRESS.md、results/*.md、圖表文字）一律使用英文。
- 例外：`docs/project_guide.html` 是使用者的個人專題指南，用繁體中文（術語保留英文）。每完成一個步驟就更新它（「報告」分頁除外，只在使用者明確要求時更新）；Claude 另外重新發佈到同一個 Claude Artifact。
- 寫入 repo 或 GitHub 的文字（文件、註解、commit、PR、留言）只用角色指稱人（例如 project owner、teammates），不寫人名、學號、帳號、電子郵件等個人資料；句子盡量省略主語。繳交給課程的計劃書與報告，作者欄依課程要求填寫。

## 工作範圍
- 只可以讀寫 `C:\Users\Admin\Desktop\CISC7402\project` 內的檔案，不可以修改此資料夾以外的任何東西。上一層 `C:\Users\Admin\Desktop\CISC7402\` 的課程講義只可讀取。
- Claude 自己的 memory 與暫存（scratchpad）資料夾不受上一條限制。
- 建立實驗環境後，執行任何 Python 指令前先啟用專案內的 `.venv`；若有 `env.ps1`，先在 PowerShell 執行 `. .\env.ps1`，確保快取寫入 `.cache\`。
- 不可以全域安裝套件；需要新套件時先詢問使用者，再加入 `requirements.txt`。

## 專案背景
- 課程：CISC 7402 Mathematics for Artificial Intelligence，兩人小組。
- 題目：課程方向 3.1.2「Can a diffusion model recognize its own bad generations?」
- 截止日期：計劃書 2026-10-25；簡報 2026-11-18 與 2026-11-25（課程指引第 5 節另寫 2026-12-04，以 TA 公告為準）；期末報告 2026-12-15。
- 格式：ICLR 2027 LaTeX 模板。計劃書正文 ≤ 2 頁、期末報告正文 ≤ 9 頁（都不含參考文獻，附錄不限）。報告需寫明每位成員的貢獻，以及在哪裡、如何使用 AI 工具。
- 主要檔案：
  - `course_project_guidelines.pdf`：課程指引。
  - `proposal_2page.tex`：計劃書兩頁版（要交的版本）。
  - `proposal_sec1-3.tex`、`proposal_sec4-5.tex`：計劃書完整版，供期末報告參考。
  - `references.bib`：已用官方來源核對過的參考文獻。
  - `reading_notes.md`：三篇論文的精讀筆記。
  - `docs/project_guide.html`：個人專題指南。
  - `README.md`、`DECISIONS.md`：程式說明與設計決定（英文）。
  - `src/`、`scripts/`：實驗程式；`results/`：執行紀錄；`data/splits/`：固定的資料切分。
  - `paper/`：論文 PDF，只留在本機，不進 repo。
  - `project_hub.html`：舊的專題手冊，已不再更新。
- 方法摘要：2D Gaussian mixture（理論）→ class-conditional DDPM on MNIST（核心）→ Stable Diffusion 1.5（延伸，時間允許才做）。壞圖由 classifier 判斷；比較三個 training-free 訊號、per-step probe 與 cloning ceiling；在同一個 condition 內計算 AUC；把可預測的時間點對照 speciation time（DDPM 寫法為 ᾱ_t = 1/Λ）。
- 時間慣例：程式內一律使用 DDPM 索引（t 越大雜訊越多）。三篇核心論文的 t 方向各不相同，引用時要換算。

## 多 agent 協作
- 同一時間只可以有一個 agent 使用 GPU 訓練。開始訓練前建立 `results\GPU.lock`，訓練結束後刪除；發現檔案已存在就不要開始訓練。
- 換 agent 或結束工作時，更新 `docs\PROGRESS.md`（英文），寫明已完成、進行中、下一步。

## Git 與 PR
- 團隊 repo 是 `Ho-Fu-Hong/26-27_CISC7402_Project`（私人 repo，remote `origin`）。
- Branch 分工：
  - `master`：全隊的主工作區，只透過 PR 更新。
  - `max-branch`：使用者的個人 branch。替使用者工作的 agent 直接在這裡 commit，每完成一個階段就開 PR 從 `max-branch` 合入 `master`。
  - `main`：GitHub 預設 branch，保持不動；是否以及何時更新由使用者決定。
- 開始工作前先 `git fetch`；`master` 有新內容時，先合入 `max-branch` 再繼續。
- 何時合併 PR 由使用者決定。
- push、開 PR、merge 前先取得使用者同意。改寫歷史只限尚未 push 的本地 branch。
- 每完成一個步驟就 git commit，commit message 用英文。
- 隊友的 branch 只讀不寫。

## 實驗紀律
- 絕對不可以捏造或估算結果；所有數字必須來自實際執行，並把指令、seed 與輸出記錄在 `results\`。
- 論文中的數字可以引用，但必須附出處（論文與表號或節號），並和我們自己的結果分開呈現。
- 任何選擇（門檻 τ、probe 超參數、時間窗口等）只可以根據 validation set，不可以使用 test set。
- 長時間執行前必須先做 smoke test。
- 資料切分固定在 `data\splits\`，random seed 寫在設定檔中，所有方法都要沿用。
- 主要實驗使用 stochastic sampler（cloning ceiling 需要它），不要改用 DDIM 這類確定性 sampler。

## 引用與學術誠信
- 只引用實際讀過的論文。寫入計劃書或報告前，用官方來源（CVF Open Access、arXiv、出版社頁面）核對作者、會議與頁碼。
- 只讀過摘要的論文，相關說法要標明是摘要層級。

## 專題指南（`docs/project_guide.html`）
- 分頁：總覽（預設顯示，含進度、截止日、下一步）、摘要、快速上手、論文、計劃書、報告。
- 「摘要」每次更新新增一個帶日期時間的區塊，每行一句重點，最新的在最上面。
- 狀態一律用標籤標示：完成／進行中／等你／注意。
- 講稿等長文附複製按鈕。
- 顏色用 CSS 變數，支援淺色與深色模式（深色不要太深、淺色不要太淺），手機寬度也要能讀，不載入任何外部資源。
- 頁內切換用程式處理；Claude Artifact 的檢視器不會跟隨 `#hash` 連結跳轉。

## Skills
- 開始新階段前，使用者可能會用 /grill-me。每題給 A／B／C 三個選項，A 為建議答案並說明理由，逐題回答。
- 呼叫 handoff 時，本專題的交接文件存於 `docs\`，並更新 `docs\PROGRESS.md`；專題路徑規則優先於 skill 的預設暫存路徑。
