# 筆電安裝步驟（SSVEP BCI 車）

適用：要帶去實驗室、**直接在本機操作**的 Windows 筆電。
（透過 VS Code Remote SSH 執行時，視窗不會出現，刺激畫面一定要在本機跑。）

## 1. 取得程式

把 `BCICarStarter_laptop.zip` 解壓縮到**路徑只有英文**的資料夾，例如：

```
C:\BCI\BCICarStarter\
```

解壓後應看到 `core\`、`final\`、`starter_car.py`、`manual_test.py` 等。

（能 SSH 到 home 時改用 git，之後更新只要 `git pull`：
`git clone -b final-ssvep "home:C:/Users/shine/Desktop/專案們/BCI_final/BCICarStarter" C:\BCI\BCICarStarter`）

## 2. 一鍵安裝（約 5–10 分鐘，需要網路）

用檔案總管打開 `C:\BCI\BCICarStarter\final\`，**點兩下 `setup.bat`**。

它會：安裝 uv → 下載 Python 3.13 → 建立 `.venv` → 安裝套件 → 自我測試。
最後出現 `OK: numpy ... | pylsl ... | pygame ...` 和綠色 `Setup done` 就完成了。

> 若 Windows 跳出「已保護您的電腦」：按「其他資訊」→「仍要執行」。

### 安裝失敗時（手動做同樣的事）

開「開始 → Windows PowerShell」，逐行貼上：

```powershell
cd C:\BCI\BCICarStarter
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# 關掉再重開 PowerShell，回到 C:\BCI\BCICarStarter 後：
$env:UV_SYSTEM_CERTS = "1"
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r final\requirements-final.txt
```

- 出現 `invalid peer certificate` → 確認有先執行 `$env:UV_SYSTEM_CERTS = "1"`。
- 找不到 `uv` 指令 → 關掉 PowerShell 重開一次（PATH 才會更新）。

## 3. 確認畫面（不需要腦波帽和車）

點兩下 **`final\run_mock.bat`**，應出現 3 個閃爍方塊和下方的模擬賽道。

- **SPACE**：啟動（顯示 ARMED）
- **W / A / D**：模擬注視 前進 / 左 / 右，**S**：注視中央（車不動）
- **R**：模擬車回起點，**ESC**：離開
- 狀態列的 fps 應穩定接近螢幕更新率（通常 60）。偏低的話：插上電源、關掉其他程式、電源模式選「最佳效能」。

## 4. 去實驗室前（在筆電上先做）

- [ ] **藍牙配對車子**：設定 → 藍牙與裝置 → 新增裝置，選 HC-05 / HC-06（PIN 通常 `1234` 或 `0000`）。
      配對後執行 `.venv\Scripts\python.exe manual_test.py --list-ports` 應看得到藍牙 COM port。
- [ ] **Cygnus**：確認 EEG 是由這台筆電上的 Cygnus 收，還是實驗室電腦經網路送 LSL。
      若經網路，第一次執行時 Windows 防火牆詢問 → 勾選「私人網路」並允許 python。
- [ ] 帶充電器。

## 5. 實驗室指令速查（都在 `C:\BCI\BCICarStarter` 執行）

> 實驗室當天照 **[LAB_SOP.md](LAB_SOP.md)** 做：一個指令 `python -m final.lab_day --subject <名字>` 依序完成檢查、錄製、校正、試車。

```powershell
.venv\Scripts\python.exe manual_test.py --check-all                    # 車 + EEG 檢查
.venv\Scripts\python.exe manual_test.py --list-streams                 # 看有哪些 LSL stream（陀螺儀？）
.venv\Scripts\python.exe -m final.step_test --profile <名字>           # 調每一步的長度
.venv\Scripts\python.exe -m final.record_session --subject <名字>      # 錄校正資料（約 4 分鐘）
.venv\Scripts\python.exe -m final.record_session --subject <名字> --freqs 8,12,15
.venv\Scripts\python.exe -m final.calibrate final\recordings\<檔名>.npz # 算門檻、存設定檔
.venv\Scripts\python.exe -m final.ssvep_car --profile <名字>           # 開車
```

結束後把 `final\recordings\`、`final\logs\`、`final\profiles\` 整包帶回來。
