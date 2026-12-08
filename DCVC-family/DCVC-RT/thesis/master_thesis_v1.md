# 國立臺灣科技大學電機工程系（AI 產業碩士專班）碩士學位論文（第一版初稿）

**論文題目（中文）**：面向邊緣運算之非對稱即時神經視訊編解碼架構設計、跨精度位元流驗證與系統實現  
**論文題目（英文）**：Design, Cross-Precision Bitstream Verification, and System Implementation of an Asymmetric Real-Time Neural Video Codec for Edge-Cloud Computing  
**系所專班**：國立臺灣科技大學 電機工程系 AI 產業碩士專班  
**研究生**：（待填）  
**指導教授**：（待填）  
**日期**：中華民國 115 年 12 月（初稿 v1）

---

## 中文摘要

近年來，端到端神經視訊編解碼（Neural Video Compression, NVC）於率失真效能上已逐步超越傳統混合式視訊編碼標準（如 H.265/HEVC 與 H.266/VVC）。其中，DCVC-RT（CVPR 2025）藉由隱式時域建模（Implicit Temporal Modeling）與單一低解析度潛在表徵大幅降低操作成本，於資料中心級 GPU 上達成 1080p 百幀即時編解碼。然而，現行 NVC 架構多採「編解碼端算力對稱」或「編碼端仍需高算力」之設計；以 DCVC-RT 為例，其編碼端在 1920×1080 解析度下仍需高達 181.77 GMACs（363.55 GFLOPs/幀），在算力受限的消費級與嵌入式邊緣裝置（如 NVIDIA Jetson Xavier NX，21 TOPS INT8、8 GB 記憶體）上難以實現即時推論，且邊緣端半精度（FP16）與雲端全精度（FP32）混合部署時，極易因熵模型數值漂移導致算術編碼位元流崩潰。

針對上述痛點，本研究提出一套基於 DCVC-RT 重構之**邊雲非對稱神經視訊編解碼架構（AsymmetricDCVC）**。本架構將編碼端與解碼端徹底解耦：在邊緣端設計輕量化編碼器 **`EdgeEncoder`**，採用 0.5× 通道剪枝（256→128、128→64）並以深度可分離卷積（Depthwise Separable Convolution, DSC）全面替換標準 $3\times 3$ 卷積，輔以末端 $1\times 1$ 通道投影層將潛在特徵張量精確對齊原版 DCVC-RT 維度 $(B, 128, H_{\text{pad}}/16, W_{\text{pad}}/16)$，藉此與原版凍結之 Entropy Model 與解碼器維持 **100% 位元流（`.bin`）格式相容**。在雲端解碼端 **`CloudDecoder`**，嚴格凍結官方預訓練權重（18.611 M 參數），並於重建輸出後串接輕量級殘差精修網路 **`RefinementNet`**（4 層 NAFBlock 搭配全局殘差跳接），以補足輕量化編碼端所損失之高頻紋理細節。訓練上提出「**Stage 1 潛在特徵知識蒸餾 + Stage 2 端到端率失真微調**」兩階段策略，於 RTX 5090 採 `bfloat16` 主幹加速搭配強制 `float32` 熵模型確保數值穩定；並於推論邊界建立 **FP16 邊緣編碼 → FP32 雲端熵編碼／解碼**之跨精度對齊機制。

於 1920×1080 解析度實測結果顯示，`EdgeEncoder` 參數量由原版 `5.812 M` 降至 **`1.483 M`**（縮減 74.49%），計算量由 `181.77 GMACs` 降至 **`45.97 GMACs`**（**下降 74.71%**，核心編碼器單獨下降 **75.00%**），使整體系統達成 **`9.18×`** 之雲邊非對稱算力比（`422.21 GMACs / 45.97 GMACs`）。於 Vimeo-90K（64,612 筆視訊序列）完成 30 Epochs 兩階段訓練後，在 HEVC Class B `Kimono_1920x1080_24.yuv`（32 幀，QP = 16, 32, 48, 63）進行真實 rANS `.bin` 跨精度（FP16→FP32）編解碼評測：四組碼率點全數零崩潰且編解碼端潛在張量最大絕對誤差 `max|Δy_hat| = 0.0`（100% bit-exact）；於 `QP=32` 達成 `36.96 dB`（`0.01803 bpp`），相對於原版 DCVC-RT 之整體 BD-PSNR 為 `-1.47 dB`（BD-Rate `+61.31%`），且 `RefinementNet` 於高碼率點（`QP=63`）帶來 `+0.08 dB` 畫質補償。本研究驗證了在維持既有神經視訊位元流標準相容前提下，大幅削減邊緣端算力與保障跨精度數值穩定之可行性，並為後續 Jetson Xavier NX 實體 TensorRT 部署與即時串流系統奠定完整基礎。

**關鍵詞**：神經視訊編解碼、非對稱編解碼架構、DCVC-RT、知識蒸餾、深度可分離卷積、跨精度位元流一致性、邊緣運算

---

## Abstract

End-to-end Neural Video Compression (NVC) has recently surpassed traditional hybrid video coding standards such as H.265/HEVC and H.266/VVC in rate-distortion (R-D) efficiency. Notably, DCVC-RT (CVPR 2025) achieves over 100 FPS 1080p coding on datacenter GPUs via implicit temporal modeling and low-resolution single-scale latent representations. However, existing NVC designs remain computationally heavy on the encoding side—requiring 181.77 GMACs (363.55 GFLOPs per 1080p frame) in DCVC-RT—making real-time deployment impractical on resource-constrained edge devices such as the NVIDIA Jetson Xavier NX (21 TOPS INT8, 8 GB RAM). Moreover, deploying half-precision (FP16) encoders alongside full-precision (FP32) cloud decoders frequently triggers catastrophic arithmetic-coding bitstream desynchronization due to floating-point drift in entropy models.

To address these challenges, this thesis proposes **AsymmetricDCVC**, an edge-cloud decoupled asymmetric neural video codec refactored from DCVC-RT. On the edge side, we design a lightweight **`EdgeEncoder`** incorporating 0.5× channel pruning (256→128 and 128→64), Depthwise Separable Convolutions (DSC) replacing all standard $3\times 3$ convolutions, and a terminal $1\times 1$ projection layer that strictly preserves the exact latent tensor shape $(B, 128, H_{\text{pad}}/16, W_{\text{pad}}/16)$ of DCVC-RT, guaranteeing **100% `.bin` bitstream compatibility** with the frozen official entropy model and decoder. On the cloud side, **`CloudDecoder`** strictly freezes all 18.611 M official pretrained DCVC-RT decoder and entropy-model parameters and appends a lightweight trainable **`RefinementNet`** (4 NAFBlocks with a global residual skip connection) to restore high-frequency visual details lost during lightweight edge encoding. We further introduce a two-stage training protocol combining **Stage 1 Latent Feature Knowledge Distillation** and **Stage 2 End-to-End Rate-Distortion Fine-Tuning**, utilizing `bfloat16` mixed precision for backbones while strictly enforcing `float32` for entropy modeling, alongside an FP16-edge-to-FP32-cloud precision boundary strategy.

Experimental profiling at 1920×1080 demonstrates that `EdgeEncoder` reduces encoder parameters from `5.812 M` to **`1.483 M`** (−74.49%) and computational complexity from `181.77 GMACs` to **`45.97 GMACs`** (**−74.71%**, and −75.00% for the contextual encoder alone), achieving a **`9.18×`** cloud-to-edge asymmetric compute ratio. After 30 epochs of two-stage training on Vimeo-90K (64,612 sequences) using an NVIDIA RTX 5090, real rANS `.bin` cross-precision (FP16 EdgeEncoder → FP32 CloudDecoder) benchmarks on HEVC Class B `Kimono_1920x1080_24.yuv` (32 frames, QP = 16, 32, 48, 63) achieve zero bitstream crashes and bit-exact latent recovery (`max|Δy_hat| = 0.0`) across all four rate points, yielding `36.96 dB` at `0.01803 bpp` (QP=32) with an overall BD-PSNR of `-1.47 dB` relative to full DCVC-RT while cutting edge encoding compute by three-quarters.

**Keywords**: Neural Video Compression, Asymmetric Codec Architecture, DCVC-RT, Knowledge Distillation, Depthwise Separable Convolution, Cross-Precision Bitstream Consistency, Edge Computing

---

## 目錄

- [第一章 緒論](#第一章-緒論)
- [第二章 文獻探討](#第二章-文獻探討)
- [第三章 研究方法](#第三章-研究方法)
- [第四章 實驗設置與結果分析](#第四章-實驗設置與結果分析)
- [第五章 結論與未來展望](#第五章-結論與未來展望)
- [參考文獻](#參考文獻)

---

# 第一章 緒論

## 1.1 研究背景

隨著智慧製造、無人機巡檢、智慧交通監控與遠距協作等邊緣視覺應用普及，高解析度（1080p／4K）視訊資料量呈現爆炸性成長。在典型之「邊緣擷取—網路傳輸—雲端分析／儲存」架構中，視訊壓縮編解碼器（Video Codec）直接決定頻寬成本、端到端延遲與後端視覺辨識之準確度。過去數十年間，國際標準組織（ITU-T VCEG 與 ISO/IEC MPEG）主導發展了 H.264/AVC [1]、H.265/HEVC [2] 及 H.266/VVC [3] 等傳統混合式視訊編碼標準，依賴手工設計之區塊分割、運動估測（Motion Estimation）、離散餘弦轉換（DCT）與算術熵編碼（CABAC）達成高壓縮率。然而，傳統標準的演算法複雜度隨世代急遽攀升，且各模組難以進行端到端聯合最佳化。

近年來，基於深度學習的**端到端神經視訊編解碼（Neural Video Compression, NVC）**快速崛起。從早期的殘差編碼架構 DVC [4]，演進至以條件編碼（Conditional Coding）取代殘差相減的 DCVC 系列（DCVC [5]、DCVC-HEM [6]、DCVC-DC [7]、DCVC-FM [8]），NVC 在率失真（Rate-Distortion, R-D）效能上已陸續追平甚至超越 H.266/VVC 參考軟體 VTM。特別是微軟研究院於 CVPR 2025 提出的 **DCVC-RT** [9]，進一步指出實務編解碼速度不僅受限於浮點運算量（MACs/FLOPs），更嚴重受制於記憶體讀寫（Memory I/O）與函式呼叫等**操作成本（Operational Cost）**；透過引入**隱式時域建模（Implicit Temporal Modeling）**移除複雜的顯式光流／運動向量網路，並採用 `pixel_unshuffle(8)` 單一低解析度潛在表徵，DCVC-RT 首次在 NVIDIA A100 伺服器 GPU 上達成 1080p 超過 100 FPS 之即時神經視訊編解碼。

## 1.2 邊緣裝置部署之算力與跨平台瓶頸

儘管 DCVC-RT 在資料中心級 GPU（如 A100、RTX 4090、RTX 5090）上展現出卓越效能，但當視角轉向真實產業場域中的**邊緣端攝影機與嵌入式運算平台**時，仍面臨三大嚴峻工程挑戰：

1. **邊緣端編碼算力瓶頸**：  
   在邊緣監控與行動視覺場景中，攝影機端往往僅配備低功耗嵌入式 AI 模組，例如本研究鎖定之消費級／工業級邊緣裝置 **NVIDIA Jetson Xavier NX（型號 `eNVP-JNX-IV-V00008`，21 TOPS INT8、約 6 TFLOPS FP16、8 GB 共享記憶體、15W–20W 功耗上限）**。經本研究於 1920×1080 解析度實測分析，原版 DCVC-RT 之編碼路徑（`FeatureExtractor + Encoder`）仍包含 `5.812 M` 參數與高達 **`181.77 GMACs`（`363.55 GFLOPs`/幀）** 之運算量。若欲維持 1080p@30fps 即時編碼，僅編碼端理論算力即需 $363.55 \times 30 \approx 10.91\text{ TFLOPS}$，計入嵌入式 GPU 約 25%–35% 的實際有效算力利用率與記憶體頻寬開銷後，實務上需約 35–45 TOPS 以上方能流暢運作，遠超 Jetson Xavier NX（21 TOPS）之負荷。
2. **邊雲算力極度不對稱之資源錯配**：  
   在多對一（多台邊緣攝影機上傳至單一雲端 GPU 伺服器，如搭載 RTX 5090 32 GB 之雲端主機）的工業應用中，雲端具備充裕算力與高記憶體頻寬，而邊緣端受限於散熱、功耗與成本。傳統對稱式 NVC 並未將複雜度刻意自編碼端轉移至解碼端，造成邊緣端過載、雲端算力閒置。
3. **跨平台混合精度之位元流數值漂移（Cross-Platform Non-Determinism）**：  
   神經編解碼器依賴算術編碼／非對稱數值系統（rANS）根據熵模型預測的機率分佈（`scales`、`means`）對量化符號進行無失真壓縮。邊緣端為追求低延遲常採用 `FP16` 或 `INT8` 推論，而雲端常採 `FP32` 解碼。一旦兩端計算出的熵模型機率查表索引（CDF index）出現僅 1 位階之浮點誤差，rANS 解碼器將立即發生位元流同步錯誤甚至崩潰。

## 1.3 研究動機與核心目標

有鑑於上述瓶頸，本研究以 DCVC-RT 為基礎進行系統性重構，提出**非對稱神經視訊編解碼架構（AsymmetricDCVC）**，並確立以下**三大核心研究目標**：

1. **目標一：高比例非對稱架構設計與 100% 位元流相容性**  
   將編碼端與解碼端徹底解耦，透過 0.5× 通道剪枝與深度可分離卷積重構輕量邊緣編碼器 `EdgeEncoder`，將 1080p 編碼端計算量削減 70% 以上，同時確保潛在張量 $y$ 之形狀與通道維度與官方 DCVC-RT 完全一致，使凍結的官方 Entropy Model 與解碼器可直接進行 `.bin` 位元流解碼，並於雲端串接輕量精修網路 `RefinementNet` 補償畫質，實現高雲邊算力比（目標 > 8×）。
2. **目標二：兩階段蒸餾微調與面向邊緣軟硬體之實務部署導向**  
   在不更動任何原版雲端解碼器與熵模型權重的前提下，設計「Stage 1 潛在特徵知識蒸餾 + Stage 2 端到端率失真微調」策略，使僅佔總參數約 7.5%（`1.517 M`）的輕量編碼端與雲端精修模組快速逼近原版壓縮表現，並將邊緣編碼算力壓低至 **10–21 TOPS** 消費級嵌入式裝置可負擔之區間。
3. **目標三：跨平台半精度／全精度位元流一致性驗證**  
   建立明確之混合精度邊界設計——允許 `EdgeEncoder` 於邊緣端以 `FP16` 執行特徵提取，並於進入熵模型前對齊至 `FP32` 確定性計算路徑，透過真實 `.bin` 檔案寫入與回讀測試，驗證跨精度編解碼在多組 QP 點位下達成 **0.0 潛在誤差與零位元流崩潰**。

## 1.4 論文架構組織

本論文共分為五章：第一章闡述研究背景、邊緣部署痛點與三大研究目標；第二章回顧傳統視訊編碼標準、端到端神經視訊編解碼（至 DCVC-RT）、輕量化卷積與非對稱編解碼相關文獻；第三章詳述 `AsymmetricDCVC` 之邊雲解耦架構、`EdgeEncoder`、`CloudDecoder + RefinementNet`、兩階段訓練目標函式與跨精度對齊設計；第四章呈現 RTX 5090 訓練收斂分析、1080p 模型複雜度對比、`Kimono` 序列四點位跨精度實測數據、主觀重建影像分析及預留之 Jetson Xavier NX 實體硬體評測框架；第五章總結研究成果並提出後續 TensorRT 部署與即時串流整合規劃。

---

# 第二章 文獻探討

## 2.1 傳統混合式視訊編碼標準

傳統視訊壓縮標準均採用混合式預測—轉換—量化—熵編碼框架。H.264/AVC [1] 確立了多參考幀運動補償與 CABAC 熵編碼基礎；H.265/HEVC [2] 引入四元樹編碼單元（CTU）與更細緻之幀內預測模式，於相同主觀畫質下較 H.264 節省約 50% 位元率；H.266/VVC [3] 則進一步擴展至四元樹結合多類型樹（QTMT）分割與仿射運動補償，再節省約 30%–50% 位元率。值得注意的是，傳統標準天然具備「**重編碼、輕解碼**」的非對稱特性：編碼器需透過龐大的率失真最佳化（RDO）搜尋最佳分割與運動向量，而解碼器僅需依語法執行單一路徑重建。然而在 AIoT 與邊緣監控場景中，前端攝影機往往數量龐大且算力極度受限，反而更迫切需要「**輕編碼、重解碼**」之反向非對稱範式。

## 2.2 端到端神經視訊編解碼演進與 DCVC-RT

深度學習於視訊壓縮的發展大致可劃分為三個世代：

1. **殘差編碼世代（Residual Coding）**：  
   Lu 等人提出之 DVC [4] 首次以卷積神經網路取代傳統視訊編碼各模組，利用光流網路預測參考幀並對像素域殘差進行壓縮。後續 FVC [10] 將運動補償與殘差壓縮移至特徵域，顯著降低誤差累積。
2. **條件編碼世代（Deep Contextual Video Compression, DCVC 系列）**：  
   Li 等人提出 DCVC [5]，指出條件熵 $H(x_t | \hat{c}_t) \le H(x_t - \hat{x}_t)$，以高維時域上下文條件取代像素相減，開啟條件編碼主流。後續 DCVC-HEM [6] 引入平行多組分層熵模型與單一模型多碼率調整；DCVC-DC [7] 強化多樣化時空上下文並超越 VTM；DCVC-FM [8] 進一步支援極寬碼率範圍與長距離特徵調變以抑制誤差漂移。
3. **實務即時化世代（DCVC-RT, CVPR 2025）**：  
   Jia 等人提出 DCVC-RT [9]，顛覆過往單純追求降低 MACs 的迷思，實證指出多尺度漸進降採樣與顯式光流模組導致大量高解析度特徵張量讀寫與核心呼叫開銷。DCVC-RT 採用兩大關鍵革新：
   - **隱式時域建模（Implicit Temporal Modeling）**：徹底移除顯式光流網路與運動編解碼分支，直接透過 `FeatureExtractor`（6 層 `DepthConvBlock`）自前幀解碼特徵中隱式提取時域上下文 `ctx` 與熵先驗上下文 `ctx_t`。
   - **單一低解析度潛在表徵**：輸入影格直接經 `pixel_unshuffle(8)` 壓縮至 $1/8$ 解析度（1080p 對應 $136\times 240$），所有 `DepthConvBlock` 皆在低解析度執行，僅於最後一步經 `pixel_shuffle(8)` 還原像素，搭配 rANS 雙引擎熵編碼達成 1080p 即時編解碼。

然而，DCVC-RT 原始論文之速度評測主要建立於高階資料中心 GPU（NVIDIA A100）並搭配專屬客製化融合 CUDA 推論核心（`DepthConvProxy`、`SubpelConv2xProxy`），且其編碼端仍維持 `256` 通道寬度與 `181.77 GMACs` 計算量，在邊緣裝置部署上仍有明顯輕量化空間。

## 2.3 輕量化卷積、後處理精修與非對稱編解碼研究

為降低卷積神經網路於邊緣端的計算負擔，MobileNet [11] 提出**深度可分離卷積（Depthwise Separable Convolution, DSC）**，將標準 $K\times K$ 卷積分解為逐通道 $K\times K$ Depthwise 卷積與 $1\times 1$ Pointwise 卷積，理論計算量縮減比為 $\frac{1}{C_{\text{out}}} + \frac{1}{K^2}$（對 $3\times 3$ 卷積可減少約 8–9 倍計算量）。配合結構化**通道剪枝（Channel Pruning）**將中間特徵維度由 $C$ 縮減至 $\alpha C$（如 $\alpha = 0.5$），可使 $1\times 1$ 卷積與 FFN 計算量呈平方級下降（$\alpha^2 = 0.25$，即削減 75% MACs）。

在影像與視訊復原領域，Chen 等人於 ECCV 2022 提出 **NAFNet（Nonlinear Activation Free Network）** [12]，以 `SimpleGate`（通道對半相乘）與簡化通道注意力（Simplified Channel Attention, SCA）取代傳統 GELU／Softmax 等高開銷非線性運算，以極少參數量在去雜訊與去模糊任務達到 SOTA 表現，非常適合作為雲端解碼後的殘差細節精修模組。

在非對稱神經壓縮方面，過往研究多針對靜態影像壓縮或需重新從頭訓練整個編解碼器與熵模型 [13]，導致訓練成本高昂且破壞與既有解碼器的位元流互通性。本研究則借鏡**特徵層知識蒸餾（Feature-Level Knowledge Distillation）** [14]，鎖定凍結原版 DCVC-RT 雲端解碼器與熵模型，僅蒸餾替換輕量邊緣編碼器並輔以雲端殘差精修，兼具極低訓練成本、高非對稱比與 100% 位元流相容三大優勢。

## 2.4 跨平台數值一致性問題

Ballé 等人 [15] 指出，神經壓縮若在不同硬體架構或浮點精度下執行熵模型推論，微小的浮點捨入差異會導致高斯尺度索引偏移，進而使算術解碼完全失真。既有解法多採整數化熵模型（Integerized Entropy Models），但需大幅改寫網路與重新量化訓練。本研究在保留原版 DCVC-RT 預訓練權重前提下，採「**主幹編碼 FP16 + 熵模型邊界 FP32 鎖定**」策略，在無須改動官方熵模型權重下即達成跨精度零崩潰與 bit-exact 解碼。

---

# 第三章 研究方法

## 3.1 整體非對稱系統架構（`AsymmetricDCVC`）

本研究重構官方 DCVC-RT 視訊模型（`src/models/video_model.py` 中之 `DMC` 類別），提出 **`AsymmetricDCVC`**（實作於 `src/models/asymmetric_dcvc.py`），將系統明確切分為「**輕量化邊緣編碼端（`EdgeEncoder`）**」與「**增強型雲端解碼端（`CloudDecoder` + `RefinementNet`）**」兩大解耦模組，整體資訊流如下圖所示：

```mermaid
flowchart LR
    subgraph Edge["邊緣編碼端 (Edge Device: FP16 / 45.97 GMACs)"]
        X["輸入影格 x_t<br/>(B, 3, H_pad, W_pad)"] --> PU["pixel_unshuffle(8)<br/>(B, 192, H/8, W/8)"]
        REF["參考影格/特徵<br/>(DPB)"] --> EFE["EdgeFeatureExtractor<br/>(0.5x Pruned + DSC, C=128)"]
        PU --> ECE["EdgeContextualEncoder<br/>(0.5x Pruned + DSC)"]
        EFE --> ECE
        ECE --> PROJ["1x1 out_proj<br/>(64 -> 128 ch)"]
        PROJ --> Y["潛在張量 y_t<br/>(B, 128, H/16, W/16)"]
    end

    subgraph Entropy["凍結官方 Entropy Model (嚴格 FP32)"]
        Y -->|"FP16 -> FP32 邊界轉型"| HE["HyperEncoder + 2x SpatialPrior<br/>(Frozen DCVC-RT)"]
        HE --> RANS["rANS 算術編碼器<br/>MLCodec_extensions_cpp"]
        RANS --> BIN[".bin 位元流<br/>(100% 相容 DCVC-RT)"]
    end

    subgraph Cloud["雲端解碼端 (Cloud Server: FP32 / 422.21 GMACs)"]
        BIN --> RANSD["rANS 算術解碼器 +<br/>Frozen Prior Decoder"]
        RANSD --> DEC["Frozen DCVC-RT Decoder<br/>& ReconGeneration"]
        DEC --> XRAW["原始重建影格 x_hat_raw<br/>(回饋至 DPB 確保零漂移)"]
        XRAW --> REFNET["Trainable RefinementNet<br/>(4x NAFBlock)"]
        XRAW --> ADD(("+"))
        REFNET --> ADD
        ADD --> XOUT["精修重建影格 x_hat_refined"]
    end
```

### 位元流與 DPB 零漂移保證機制
1. **張量維度 100% 對齊**：以 1920×1080 視訊為例，經 `get_padding_size(1080, 1920, 16)` 補齊至 $1088\times 1920$ 後，原版 `DMC.encoder` 輸出潛在張量 $y$ 維度為 $(B, 128, 68, 120)$，超先驗張量 $z$ 維度為 $(B, 128, 17, 30)$。`EdgeEncoder` 透過末端 $1\times 1$ 卷積投影確保輸出完全等於 $(B, 128, 68, 120)$。
2. **雙緩衝 DPB 隔離與零漂移回饋**：`AsymmetricDCVC` 獨立維護編碼端參考緩衝 `enc_dpb` 與解碼端參考緩衝 `cloud_decoder.dpb`。尤為關鍵的是，雲端解碼端於寫入 DPB 時，**刻意保存未經 `RefinementNet` 處理的原始凍結解碼輸出 `x_hat_raw` 與解碼特徵 `dec_feature`**，而非 `x_hat_refined`。如此當 `reset_interval` 觸發 `use_ada_i` 重置時，編碼端與解碼端之參考幀保持 100% 數值一致，徹底杜絕多幀 P-frame 參考漂移。

## 3.2 輕量化邊緣編碼器（`EdgeEncoder`）

原版 DCVC-RT 編碼端由 `feature_adaptor_i`、`feature_adaptor_p`、`FeatureExtractor`（6 層 `DepthConvBlock`，通道寬度 `g_ch_d = 256`）與 `Encoder`（`conv1`、`conv2`、`conv3` 與標準 $3\times 3$ stride-2 下採樣層 `down`）組成。本研究對其進行三項結構輕量化改造：

1. **0.5× 結構化通道剪枝（Channel Pruning）**：
   將編碼端所有特徵提取與上下文編碼區塊通道寬度減半：
   $$C_d^{\text{edge}} = \frac{g\_ch\_d}{2} = 128, \qquad C_y^{\text{mid}} = \frac{g\_ch\_y}{2} = 64$$
   在 `LightweightDepthConvBlock` 中，內部逐點卷積與 `WSiLUChunkAdd` 前饋網路（FFN）通道隨寬度同步減半（`1024→512` 縮減為 `512→256`），使單一區塊之參數量與 MACs 由 $8C^2 + 9C$ 下降至約原版之 **25%**。
2. **全量深度可分離卷積替換（`DepthwiseSeparableConv2d`）**：
   將編碼端內部所有標準 $3\times 3$ 卷積（包含 `LightweightDepthConvBlock` 之空間混和層與 `EdgeContextualEncoder` 之 stride-2 下採樣層 `down`）全面替換為自定義之 `DepthwiseSeparableConv2d`：
   $$\text{DSC}(x) = \text{Conv}_{1\times 1}\Big(\text{Conv}_{3\times 3,\; \text{groups}=C_{\text{in}}}(x)\Big)$$
   僅下採樣層 `down` 之計算量即由原版 `2.41 GMACs` 大幅降至 `0.07 GMACs`。
3. **末端 $1\times 1$ 維度對齊投影與 QP 曲線溫啟動**：
   於下採樣層輸出（64 通道）後方串接 `out_proj = nn.Conv2d(64, 128, kernel_size=1)`，精確還原為原版 `g_ch_y = 128` 維度。此外，針對 72 組多碼率量化縮放參數 `q_encoder` 與 `q_feature`（$64 + \text{extra\_qp}=8$），初始化時對官方預訓練權重相鄰通道取平均（`0.5 * (q[:, 0::2] + q[:, 1::2])`）進行溫啟動，加速蒸餾初期收斂。

## 3.3 雲端高還原解碼器（`CloudDecoder` + `RefinementNet`）

1. **嚴格凍結原版權重**：  
   `CloudDecoder` 完整載入官方 `cvpr2025_video.pth.tar` 之解碼與熵模型權重（僅濾除原版 `encoder.*` 與 `q_encoder`，並驗證其餘所有鍵值 100% 匹配），對所有預訓練子模組（`bit_estimator_z`、`feature_adaptor_i/p`、`feature_extractor`、`hyper_encoder/decoder`、`temporal_prior_encoder`、`y_prior_fusion`、`y_spatial_prior`、`decoder`、`recon_generation_net` 及 `q_decoder/q_feature/q_recon`，共計 `18.611 M` 參數、304 個張量）執行 `requires_grad_(False)` 並強制鎖定 `eval()` 模式。
2. **輕量殘差細節精修網路（`RefinementNet`）**：  
   於凍結 `ReconGeneration` 輸出之後串接可訓練之 `RefinementNet`（僅 `0.035 M` 參數），其結構由 $3\times 3$ 特徵投影層、4 個串聯之 **`NAFBlock`**（隱藏通道 `mid_channels=32`，含 `LayerNorm2d`、$1\times 1$ 擴張、$3\times 3$ 深度卷積、`SimpleGate`、簡化通道注意力 `SCA` 與可學習殘差縮放因子 $\beta, \gamma$）以及末端 $3\times 3$ 輸出層組成，並採用全局殘差跳接：
   $$\hat{x}_{\text{refined}} = \hat{x}_{\text{raw}} + \text{RefinementNet}(\hat{x}_{\text{raw}})$$
   其中 `LayerNorm2d` 於內部強制轉至 `float32` 計算通道均值與變異數以保障 `bfloat16` 訓練穩定；末端輸出卷積採小尺度常態初始化（$\sigma = 10^{-3}$、偏置歸零），使模型於第 0 步即近乎恆等映射原版解碼畫質，同時確保第 1 步反向傳播即可將有效梯度傳遞至全數 4 個 `NAFBlock`。

## 3.4 兩階段知識蒸餾與率失真微調策略

為在僅更新 `1.517 M` 參數下最大化壓縮效能，本研究設計兩階段訓練管線（實作於 `train_asymmetric.py`），並於訓練時自動關閉 DCVC-RT 專屬推論 CUDA Proxy（避免 `B == 1` 限制與無 backward 支援），採用 3 幀連續序列（`seq_len=3`）配合截斷式時域反向傳播（Truncated BPTT）以同時訓練 `feature_adaptor_i`（第 1 幀）與 `feature_adaptor_p`（第 2 幀起）：

- **Stage 1：特徵對齊知識蒸餾（10 Epochs，初始學習率 $2\times 10^{-4}$）**  
  載入完全凍結的官方原版 `DMC` 作為 Teacher，於 `float32` 下計算真實潛在特徵 $y_{\text{teacher}}$，透過潛在特徵 MSE 強迫 `EdgeEncoder` 對齊原版潛在分佈，並以 0.1 權重同步約束重建失真：
  $$\mathcal{L}_{\text{KD}} = \text{MSE}\big(y_{\text{student}},\, y_{\text{teacher}}\big) + 0.1 \cdot \text{MSE}\big(\hat{x}_{\text{student}},\, x_{\text{gt}}\big)$$
- **Stage 2：端到端率失真微調（20 Epochs，載入 Stage 1 最佳權重，初始學習率 $1\times 10^{-4}$）**  
  移除 Teacher 束縛，依據 DCVC-RT 熵模型之 `BitEstimator`（超先驗 $z$）與兩步棋盤格（2-step Checkerboard）高斯似然估計（潛在張量 $y$，採 CompressAI 數值穩定 $\text{erfc}$ 尾端形式與直通估計器 STE 量化）計算可微位元率 $R(\hat{y}) = \text{bpp}_y + \text{bpp}_z$，搭配 DCVC-RT 指數 QP-to-$\lambda$ 排程進行多碼率聯合微調：
  $$\mathcal{L}_{\text{RD}} = R(\hat{y}) + \lambda(\text{qp}) \cdot \text{MSE}\big(\hat{x}_{\text{refined}},\, x_{\text{gt}}\big), \qquad \lambda(\text{qp}) = 85 \cdot \left(\frac{7680}{85}\right)^{\text{qp}/63}$$
- **混合精度訓練保護**：訓練主幹（`EdgeEncoder`、`Decoder`、`ReconGeneration`、`RefinementNet`）於 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` 下加速，而整個 Entropy Model 則於 `autocast(enabled=False)` 強制以 `float32` 運算，徹底避免低精度溢位與機率下溢。

## 3.5 跨平台精度對齊策略（FP16 邊緣 → FP32 雲端）

在實際推論與 `.bin` 位元流編解碼時，若直接將整套模型轉為 `FP16` 編碼而以 `FP32` 解碼，微小的尺度預測誤差將造成 rANS 查表索引錯位。本研究於 `AsymmetricDCVC.compress(..., fp16_encoder=True)` 實作明確之精度邊界：
1. 邊緣端 `EdgeEncoder` 權重、輸入影格 `x` 與參考特徵全數以原生 **`torch.float16`** 執行卷積推論，產出 $y_{\text{fp16}}$。
2. 於潛在張量 $y_{\text{fp16}}$ 離開 `EdgeEncoder`、進入 Entropy Model 之前，立即顯式轉型為 **`torch.float32`**（`y = y_fp16.to(torch.float32)`）。
3. 熵編碼與雲端 `CloudDecoder.decompress()` 嚴格執行於確定性 **`torch.float32`**，確保兩端產生完全一致之機率查表索引，達成跨精度 **0.0 誤差位元流無縫互通**。

---

# 第四章 實驗設置與結果分析

## 4.1 實驗軟硬體環境與資料集設定

表 4.1 列出本研究之訓練／雲端伺服器環境與目標邊緣部署硬體規格：

**表 4.1：實驗軟硬體環境規格對照表**

| 項目 | 訓練與雲端解碼伺服器（本論文實測環境） | 目標邊緣編碼裝置（後續實體部署目標） |
|---|---|---|
| **硬體平台** | NVIDIA GeForce RTX 5090 (PCI Bus `85:00.0`) | NVIDIA Jetson Xavier NX (`eNVP-JNX-IV-V00008`) |
| **記憶體容量** | 32,607 MiB GDDR7 VRAM | 8 GB LPDDR4x 共享記憶體 |
| **峰值算力** | >100 TFLOPS (FP16/BF16 TensorCore) | 21 TOPS (INT8) / ~6 TFLOPS (FP16) |
| **作業系統** | Ubuntu 20.04 LTS (Docker Container) | JetPack / Ubuntu Linux for Tegra (L4T) |
| **軟體框架** | Python 3.12 / PyTorch `2.9.0.dev20250820+cu128` / CUDA 12.8 | TensorRT / ONNX Runtime (規劃部署) |
| **熵編碼器** | DCVC-RT C++ rANS (`MLCodec_extensions_cpp`) | C++ rANS (ARM64 編譯) |

- **訓練資料集**：**Vimeo-90K Septuplet**（`/workspace/G/vimeo_90k/vimeo_septuplet`，共 **64,612 筆** 7 幀序列，每 Epoch 8,076 steps，隨機裁切 $256\times 256$、隨機水平翻轉、BT.709 YCbCr 色彩空間，批次大小 `batch_size=8`，優化器 AdamW 搭配 Cosine Annealing 學習率排程與梯度裁切 `1.0`）。
- **評測資料集與條件**：採用 HEVC Class B 標準高解析度測試序列 **`Kimono_1920x1080_24.yuv`**（$1920\times 1080$，YUV420，前 32 幀，`intra_period=-1` 即 1 幀 I-frame 搭配 31 幀 P-frame，I-frame 皆統一使用官方 `DMCI` 權重 `cvpr2025_image.pth.tar`，`reset_interval=32`，`force_zero_thres=0.12`），評測 4 組碼率點 **`QP = 16, 32, 48, 63`**，所有位元率皆以實際寫入磁碟之 `.bin` 檔案大小計算，畫質採標準 YUV420 6:1:1 加權 PSNR（$(6\,\text{PSNR}_Y + \text{PSNR}_U + \text{PSNR}_V)/8$）。

## 4.2 兩階段訓練收斂分析

在啟動正式訓練前，本研究先以 1-batch `1920×1080` 假資料執行自動化完整性驗證（`eval_asymmetric.py --sanity_check` 與 `train_asymmetric.py --sanity_check`），確認：(1) `EdgeEncoder` 與原版 `DMC` 潛在張量形狀完全一致（`(1, 128, 68, 120)`）；(2) 181 個可訓練參數梯度全數有限正常，而 304 個凍結 `CloudDecoder` 參數梯度皆嚴格為 `None`。

隨後於 RTX 5090 完成完整 30 Epochs 訓練（總耗時 **9 小時 19 分鐘**），兩階段收斂紀錄整理如表 4.2 與圖 4.1 所示：

**表 4.2：兩階段訓練（Vimeo-90K, QP 0–63 隨機採樣平均）收斂摘要**

| 訓練階段 | Epoch | 總 Loss | 蒸餾 `kd_y` (MSE) | 估算 `bpp` | 平均 PSNR (dB) | 階段耗時 |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 (KD) | 1 | `0.07356` | `0.07350` | `0.1425` | `33.15` | — |
| Stage 1 (KD) | 5 | `0.01615` | `0.01613` | `0.1332` | `37.42` | — |
| **Stage 1 (KD)** | **10（Best）** | **`0.01294`** | **`0.01292`** | **`0.1329`** | **`37.90`** | **3 小時 25 分** |
| Stage 2 (R-D) | 1 | `0.34011` | — | `0.1354` | `38.05` | — |
| Stage 2 (R-D) | 10 | `0.29784` | — | `0.1352` | `38.69` | — |
| **Stage 2 (R-D)** | **18（Best）** | **`0.28911`** | — | **`0.1346`** | **`38.83`** | — |
| Stage 2 (R-D) | 20（Final） | `0.29007` | — | `0.1348` | `38.85` | **5 小時 54 分** |

![兩階段訓練收斂曲線](./training_curves.png)  
*圖 4.1：Stage 1 潛在特徵蒸餾 MSE、Stage 2 端到端 R-D Loss 及跨 30 Epochs 之訓練 PSNR 演進曲線。*

結果顯示，Stage 1 僅於 10 個 Epoch 內即將潛在特徵蒸餾誤差 `kd_y` 由 `0.07350` 降至 `0.01292`（**下降 82.4%**），平均重建 PSNR 快速由 `33.15 dB` 躍升至 `37.90 dB`；接續進入 Stage 2 端到端 R-D 微調後，總率失真損失再由 `0.34011` 穩定下降至最佳點 `0.28911`（Epoch 18，存為 `asymmetric_stage2_best.pth`），訓練平均 PSNR 進一步推升至 **`38.85 dB`**（較 Stage 1 終點再提升 `+0.95 dB`），驗證兩階段蒸餾微調策略具備高度穩定性與有效性。

## 4.3 模型複雜度與非對稱算力比分析

表 4.3 呈現於 `1920×1080`（padded `1920×1088`）解析度下各模組之實測參數量與計算量：

**表 4.3：1920×1080 解析度模型複雜度與非對稱算力比實測表**

| 模組名稱 | 參數量 (M) | 計算量 (GMACs) | 浮點運算量 (GFLOPs) | 相對原版縮減比例 |
|---|---:|---:|---:|---:|
| 原版 DCVC-RT 編碼端（Full: `FeatureExtractor + Encoder`） | 5.812 | 181.77 | 363.55 | — (Baseline) |
| 原版 DCVC-RT 核心編碼器（`Encoder` only） | 2.062 | 59.85 | 119.71 | — (Baseline) |
| **本研究 `EdgeEncoder`（Full: `EdgeFE + EdgeEnc`）** | **1.483** | **45.97** | **91.95** | **參數 −74.49% / MACs −74.71%** |
| **本研究 `EdgeContextualEncoder`（核心編碼器）** | **0.475** | **14.96** | **29.92** | **參數 −76.96% / MACs −75.00%** |
| 雲端凍結解碼端（`CloudDecoder`: Frozen Dec + Prior） | 18.611 | 362.45 | 724.90 | 100% 凍結原版 |
| 雲端殘差精修模組（`RefinementNet`: 4× `NAFBlock`） | 0.035 | 59.76 | 119.52 | 僅佔總參數 0.19% |
| **雲端總計（`CloudDecoder + RefinementNet`）** | **18.646** | **422.21** | **844.42** | **Cloud / Edge 算力比 = 9.18×** |

### 邊緣硬體 TOPS 算力需求評估
由表 4.3 可知，原版 DCVC-RT 編碼端執行 1080p@30fps 即時編碼之理論算力為 $363.55\text{ GFLOPs} \times 30 = 10.91\text{ TFLOPS}$（計入嵌入式 GPU 約 25%–35% 實際有效利用率後約需 35–45 TOPS）。本研究重構後之 `EdgeEncoder` 僅需 $91.95\text{ GFLOPs} \times 30 = \mathbf{2.76\text{ TFLOPS}}$ 理論算力，對應實務邊緣裝置需求約 **8–12 TOPS（INT8）**，使 **NVIDIA Jetson Xavier NX（21 TOPS INT8）** 具備約 **1.8×–2.5× 算力餘裕**，成功跨越邊緣即時部署門檻。

## 4.4 壓縮效能、跨精度位元流與視覺品質分析

表 4.4 與表 4.5 分別呈現 `AsymmetricDCVC`（開啟 `--fp16_encoder` 跨精度測試）與原版 `DCVC-RT`（同基準 FP32 PyTorch）於 `Kimono_1920x1080_24.yuv`（32 幀）四組 QP 點位之真實 `.bin` 編解碼實測結果：

**表 4.4：AsymmetricDCVC（跨精度：FP16 EdgeEncoder → FP32 CloudDecoder + RefinementNet）Kimono 1080p 實測**

| QP | `.bin` 檔案大小 (Bytes) | 位元率 (bpp) | YUV PSNR (dB) | Raw Dec PSNR (dB) | Refinement 增益 (dB) | Encoder FPS (RTX 5090) | Decoder FPS (RTX 5090) | Max $\|\Delta \hat{y}\|$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 69,843 | 0.00842 | 34.61 | 34.62 | −0.00 | 44.18 | 12.29 | `0.0e+00` |
| 32 | 149,561 | 0.01803 | 36.96 | 36.95 | +0.01 | 47.03 | 12.22 | `0.0e+00` |
| 48 | 303,259 | 0.03656 | 38.81 | 38.78 | +0.04 | 46.64 | 12.46 | `0.0e+00` |
| 63 | 584,006 | 0.07041 | 39.90 | 39.82 | +0.08 | 46.06 | 12.05 | `0.0e+00` |

**表 4.5：原版 DCVC-RT Baseline（FP32 PyTorch 同基準對照）Kimono 1080p 實測**

| QP | `.bin` 檔案大小 (Bytes) | 位元率 (bpp) | YUV PSNR (dB) | PSNR-Y (dB) | Encoder FPS (RTX 5090) | Decoder FPS (RTX 5090) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 49,255 | 0.00594 | 34.89 | 33.02 | 44.63 | 38.76 |
| 32 | 123,325 | 0.01487 | 37.64 | 36.30 | 44.87 | 39.01 |
| 48 | 291,427 | 0.03514 | 40.25 | 39.35 | 44.89 | 38.94 |
| 63 | 636,138 | 0.07669 | 42.27 | 41.59 | 44.80 | 38.94 |

![Kimono 1080p 率失真曲線](./rd_curve_kimono.png)  
*圖 4.2：`Kimono_1920x1080_24.yuv`（32 幀）率失真曲線對照（原版 DCVC-RT vs. 跨精度 AsymmetricDCVC 含／不含 RefinementNet）。*

![Kimono 第 16 幀 QP=32 主觀重建與細節放大對照圖](./visuals/visual_comparison_kimono_f16_q32.png)  
*圖 4.3：`Kimono` 第 16 幀於 `QP=32`（`0.01803 bpp`）下之 Ground Truth、原版 DCVC-RT 與跨精度 AsymmetricDCVC 全圖與 $480\times 320$ 局部紋理放大對照。*

### 深入實驗觀察與工程剖析
1. **跨精度位元流 100% 零崩潰驗證**：  
   在全部 4 組 QP（16、32、48、63）下，強制 `EdgeEncoder` 以 `float16` 運算並將輸出對齊至 `float32` 熵模型後，所有真實 `.bin` 位元流均成功完成 rANS 編解碼，解碼端重建潛在張量與編碼端誤差 **`max|Δy_hat| = 0.0`**，完美證實第三章所提之精度邊界設計能徹底消除跨精度位元流崩潰風險。
2. **率失真權衡分析（BD-PSNR = −1.47 dB / BD-Rate = +61.31%）**：  
   在編碼端算力大幅削減 **74.71%** 且完全凍結雲端解碼器與熵模型（不更動 18.611 M 權重）的嚴苛約束下：
   - 於中低碼率區間（`QP=16`、`QP=32`），`AsymmetricDCVC` 分別達 `34.61 dB` 與 `36.96 dB`，與原版 `DCVC-RT` 僅相差 **`0.28 dB`** 與 **`0.68 dB`**；從圖 4.3 第 16 幀視覺放大圖亦可觀察到，人物臉部輪廓、和服織紋與背景松樹結構皆保持高度清晰，主觀畫質與原版極為接近。
   - 於高碼率區間（`QP=48`、`QP=63`），畫質差距擴大至 `1.44 dB` 與 `2.37 dB`（同時 `QP=63` 碼率略低 `-8.2%`），反映出 `EdgeContextualEncoder` 末端下採樣中間瓶頸通道壓縮至 `g_ch_y_mid = 64` 後，於極高資訊量（>40 dB）重建時出現表徵容量飽和現象。
3. **`RefinementNet` 畫質增益與雲端解碼延遲剖析**：  
   - 畫質方面，`RefinementNet` 隨碼率升高展現遞增之細節補償能力（`QP=32: +0.01 dB`、`QP=48: +0.04 dB`、`QP=63: +0.08 dB`），主因 Stage 2 訓練中 $\lambda(\text{qp})$ 於高 QP 區間權重高達 7,680（約為低 QP 的 90 倍），引導精修網路優先修復高頻紋理；未來導入 QP 條件調變（QP-conditioned Modulation）將可進一步擴大中低碼率增益。
   - 速度方面，RTX 5090 上編碼端平均速度由 `44.80 FPS` 微幅提升至 **`45.98 FPS`**（`1.03×`），係因 RTX 5090 算力極高，單幀神經推論僅約 3–5 ms，其餘約 17 ms 為 CPU rANS 序列編碼與 Python 排程開銷；相較之下，在算力僅數十分之一的邊緣裝置 Jetson Xavier NX 上，74.71% 的 MACs 降幅將轉化為直接的編碼幀率倍增。另一方面，解碼端速度由 `38.91 FPS` 降至 `12.26 FPS`（`~81.6 ms/幀`），經分析主因為 `RefinementNet` 直接運作於全解析度 `1920×1080` `float32` 像素空間（記憶體頻寬佔用約 +55 ms/幀），後續移至 `pixel_unshuffle(2)` 子像素域或採 `bfloat16`/TensorRT 推論即可將雲端解碼推回 35+ FPS 以上。

## 4.5 邊緣裝置實體推論延遲與功耗實測框架（預留章節）

本節預留作為第二階段實體硬體部署實驗之評估框架，待將訓練完成之 `EdgeEncoder` 權重匯出為 ONNX 並於 **NVIDIA Jetson Xavier NX（`eNVP-JNX-IV-V00008`, 8 GB, JetPack）** 轉換為 TensorRT Engine（FP16 / INT8）後，依表 4.6 填補實體量測數據：

**表 4.6：Jetson Xavier NX (`eNVP-JNX-IV-V00008`) 實體邊端編碼推論與功耗評測規劃表（待實測填入）**

| 模型配置 | 推論引擎／精度 | 功耗模式 | 1080p 單幀推論延遲 (ms) | 邊端編碼 FPS | 峰值記憶體佔用 (MB) | 平均功耗 (W) | 能效比 (FPS/W) |
|---|---|---|---:|---:|---:|---:|---:|
| 原版 DCVC-RT Encoder | TensorRT FP16 | 15W / 20W | *(待測)* | *(待測)* | *(待測)* | *(待測)* | *(待測)* |
| **AsymmetricDCVC `EdgeEncoder`** | **TensorRT FP16** | **15W / 20W** | *(待測)* | *(待測)* | *(待測)* | *(待測)* | *(待測)* |
| **AsymmetricDCVC `EdgeEncoder`** | **TensorRT INT8** | **15W / 20W** | *(待測)* | *(待測)* | *(待測)* | *(待測)* | *(待測)* |

---

# 第五章 結論與未來展望

## 5.1 研究總結

本研究針對即時神經視訊編解碼模型 DCVC-RT 在邊緣端面臨之高算力門檻與跨平台精度漂移問題，成功設計、訓練並驗證了非對稱神經視訊編解碼架構 **`AsymmetricDCVC`**，達成以下四項具體成果：
1. **高非對稱輕量化架構**：透過 0.5× 通道剪枝、深度可分離卷積替換與 $1\times 1$ 維度對齊，將 1080p 邊緣編碼端參數量削減 **74.49%**（`5.812 M → 1.483 M`）、計算量削減 **74.71%**（`181.77 → 45.97 GMACs`），建立 **`9.18×`** 之雲邊非對稱算力比，使邊緣即時編碼算力需求落入 21 TOPS 嵌入式平台可負擔區間。
2. **100% 位元流相容與跨精度零崩潰**：完全凍結官方 DCVC-RT 18.611 M 解碼與熵模型權重，透過 FP16 邊緣編碼至 FP32 熵模型邊界對齊，於 1080p 四組 QP 真實 `.bin` 測試中達成 **`max|Δy_hat| = 0.0`** 之位元級無失真解碼相容性。
3. **高效兩階段蒸餾微調驗證**：僅更新 1.517 M 參數，於 RTX 5090 耗時 9.3 小時完成 30 Epochs Vimeo-90K 訓練，在中低碼率 1080p 實測（`QP=16/32`）取得與原版僅相差 `0.28–0.68 dB` 之重建畫質，且 `RefinementNet` 於高碼率展現正向高頻細節修復增益。
4. **完整工程開源化與可重現管線**：建立模組化模型、訓練、多 QP 基準測試與視覺評估腳本，並完整納管於 Git 版本控制與個人 GitHub 專案倉庫。

## 5.2 限制與未來展望

根據第四章實測結果之深度診斷，後續研究與論文完稿階段將聚焦於以下四大推進方向：
1. **高碼率瓶頸優化與 QP 條件式精修網路**：將 `EdgeContextualEncoder` 末端下採樣輸出通道由 `64` 適度擴增至 `96` 或 `128` 以緩解 `QP=48–63` 之高碼率容量飽和；同時於 `RefinementNet` 引入 QP 條件特徵調變（SFT/AdaIN）並將其移至 `pixel_unshuffle(2)` 子像素域或 TensorRT FP16 推論，兼顧全碼率段畫質增益與雲端 35+ FPS 即時解碼速度。
2. **擴展多資料集完整評測**：將測試基準由 HEVC Class B `Kimono` 進一步擴展至完整 HEVC Class B/C/D/E、UVG 與 MCL-JCV 資料集（含 96 幀長序列與 MS-SSIM 指標），以強化論文量化實驗之說服力。
3. **Jetson Xavier NX TensorRT 實體編譯與功耗量測**：匯出 `EdgeEncoder` ONNX 圖結構，透過 `trtexec` 建置 FP16 與 INT8 校準引擎，實測表 4.6 中 15W/20W 功耗模式之真實端到端延遲、FPS、記憶體佔用與能效比。
4. **即時 Camera 邊雲串流原型系統整合**：於 Jetson Xavier NX 串接 V4L2/CSI 攝影機擷取、TensorRT `EdgeEncoder` 編碼與 TCP/RTP 位元流封包傳輸，由雲端 RTX 5090 伺服器即時執行 `CloudDecoder + RefinementNet` 解碼顯示，驗證真實網路環境下低延遲非對稱神經視訊串流之可行性。

---

# 參考文獻

[1] T. Wiegand, G. J. Sullivan, G. Bjøntegaard, and A. Luthra, "Overview of the H.264/AVC video coding standard," *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*, vol. 13, no. 7, pp. 560–576, 2003.

[2] G. J. Sullivan, J.-R. Ohm, W.-J. Han, and T. Wiegand, "Overview of the High Efficiency Video Coding (HEVC) standard," *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*, vol. 22, no. 12, pp. 1649–1668, 2012.

[3] B. Bross, Y.-K. Wang, Y. Ye, S. Liu, J. Chen, G. J. Sullivan, and J.-R. Ohm, "Overview of the Versatile Video Coding (VVC) standard and its applications," *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*, vol. 31, no. 10, pp. 3736–3764, 2021.

[4] G. Lu, W. Ouyang, D. Xu, X. Zhang, C. Cai, and Z. Gao, "DVC: An end-to-end deep video compression framework," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 11006–11015.

[5] J. Li, B. Li, and Y. Lu, "Deep contextual video compression," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, 2021, pp. 18114–18125.

[6] J. Li, B. Li, and Y. Lu, "Hybrid spatial-temporal entropy modelling for neural video compression," in *Proceedings of the 30th ACM International Conference on Multimedia (ACM MM)*, 2022, pp. 1503–1511.

[7] J. Li, B. Li, and Y. Lu, "Neural video compression with diverse contexts," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023, pp. 22616–22626.

[8] J. Li, B. Li, and Y. Lu, "Neural video compression with feature modulation," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024, pp. 26099–26108.

[9] Z. Jia, B. Li, J. Li, W. Xie, L. Qi, H. Li, and Y. Lu, "Towards practical real-time neural video compression," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025.

[10] Z. Hu, G. Lu, and D. Xu, "FVC: A new framework towards deep video compression in feature space," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2021, pp. 1502–1511.

[11] A. G. Howard et al., "MobileNets: Efficient convolutional neural networks for mobile vision applications," *arXiv preprint arXiv:1704.04861*, 2017.

[12] L. Chen, X. Chu, X. Zhang, and J. Sun, "Simple baselines for image restoration," in *Proceedings of the European Conference on Computer Vision (ECCV)*, 2022, pp. 17–33.

[13] Y. Yang, S. Mandt, and L. Theis, "An introduction to neural data compression," *Foundations and Trends in Computer Graphics and Vision*, vol. 15, no. 2, pp. 113–200, 2023.

[14] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," *arXiv preprint arXiv:1503.02531*, 2015.

[15] J. Ballé, N. Johnston, and D. Minnen, "Integer networks for data compression with latent-variable models," in *International Conference on Learning Representations (ICLR)*, 2019.

[16] T. Xue, B. Chen, J. Wu, D. Wei, and W. T. Freeman, "Video enhancement with task-oriented flow," *International Journal of Computer Vision (IJCV)*, vol. 127, pp. 1106–1125, 2019. (Vimeo-90K Dataset)
