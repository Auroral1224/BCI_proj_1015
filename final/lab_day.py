"""
Lab day, one command: channel check -> record -> calibrate -> verify -> test drive.

Run from the repository root:
  python -m final.lab_day --subject alice                       # hybrid (default since 12/11): clench combos
  python -m final.lab_day --subject alice --from calibrate      # already recorded
  python -m final.lab_day --subject labtest --mock-eeg --mock-car --yes --drive-s 10   # no hardware
  python -m final.lab_day --subject alice --mode ssvep          # SSVEP (no response on 12/8, kept as option)
  python -m final.lab_day --subject alice --turns ssvep         # clench forward, SSVEP turns (mode B)
Hybrid turning follows the profile's hybrid.turns_by: "clench" (default; clench x2 / x3) or
"blink" (blink x2 / x3).

Between steps: Enter = run the step, s = skip it, q = quit.
Each step calls the existing tools (record_session, calibrate, online_check, ssvep_car) as
subprocesses, so what runs here is exactly what runs when they are used alone.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python final/lab_day.py`

from final.config import CAR_NAME, LOG_DIR, RECORDING_DIR, load_profile, ordered_freqs, turn_settings  # noqa: E402
from final.hybrid import active_actions, turns_by  # noqa: E402
from final.record_session import build_plan  # noqa: E402

STEPS = ("check", "record", "calibrate", "verify", "drive")
TITLES = {"check": "連線與通道檢查", "record": "錄製校正資料", "calibrate": "校正（算門檻、存設定檔）",
          "verify": "驗證（畫面提示＋自動對答案）", "drive": "試車"}
# record_session parameters used here (passed explicitly so the time estimate matches the run)
REC = {"reps": 5, "cue": 1.5, "stim": 5.0, "rest": 2.5, "eyes_blocks": 3, "eyes": 6.0, "idle_per_block": 2}
CHECK_S = 3.0          # seconds of EEG judged by the channel check

if hasattr(sys.stdout, "reconfigure"):   # never crash on a console that cannot print a character
    sys.stdout.reconfigure(errors="replace")


class Quit(Exception):
    pass


def ask(msg: str, args) -> str:
    """Prompt; returns '' (Enter), 's', 'q' or other text lower-cased. --yes answers Enter."""
    if args.yes:
        print(f"{msg} [--yes: Enter]")
        return ""
    try:
        ans = input(msg).strip().lower()
    except EOFError:            # input ran out (piped answers): stop rather than guess
        ans = "q"
    if ans == "q":
        raise Quit()
    return ans


def header(i: int, step: str):
    print("\n" + "=" * 64 + f"\n 步驟 {i + 1}/{len(STEPS)}：{TITLES[step]}\n" + "=" * 64)


def run_module(module: str, *argv: str) -> int:
    cmd = [sys.executable, "-m", f"final.{module}", *argv]
    print("$ " + " ".join(cmd[1:]), flush=True)
    return subprocess.call(cmd, cwd=str(Path(__file__).resolve().parent.parent))


def latest_recording(subject: str, hybrid: bool = False):
    """Newest SSVEP recording of the subject, or (hybrid=True) newest hybrid_calibrate recording."""
    hyb = f"{subject}_hybrid_"
    recs = [p for p in RECORDING_DIR.glob(f"{hyb if hybrid else subject + '_'}*.npz")
            if hybrid or not p.name.startswith(hyb)]
    recs.sort(key=lambda p: p.stat().st_mtime)
    return recs[-1] if recs else None


# ---------------------------------------------------------------- step 1
def step_check(args, ctx) -> bool:
    from final.eeg_source import EEGSource
    from final.ssvep import SSVEPClassifier

    while True:
        try:
            src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
            break
        except RuntimeError as e:
            print(f"\n[錯誤] {e}")
            print("  -> 確認 Cygnus 已開始串流（LSL 打開）、與這台電腦在同一網路；防火牆允許 python。")
            if ask("  Enter = 重試、s = 跳過檢查、q = 離開： ", args) == "s":
                return True
    try:
        need = int(CHECK_S * src.fs)
        t0, n0 = time.time(), src.n_total
        deadline = t0 + CHECK_S + 5.0
        while src.n_total - n0 < need and time.time() < deadline:
            time.sleep(0.1)
        got = src.n_total - n0
        rate = got / max(time.time() - t0, 1e-6)
        raw, _ = src.latest(need)
    finally:
        src.close()
    print(f"\n  標稱取樣率 {src.fs} Hz，實測約 {rate:.0f} Hz（{got} 筆 / {CHECK_S:g} 秒）")
    if raw is None:
        print("  [錯誤] 收不到足夠的資料：stream 有找到但沒有在送資料。")
        return ask("  Enter = 仍繼續、q = 離開： ", args) == ""
    if rate < 0.8 * src.fs:
        print("  [警告] 實際收到的資料明顯少於取樣率：藍牙/網路不穩，靠近一點或換 USB 接收器。")

    x = raw - raw.mean(axis=1, keepdims=True)
    good = SSVEPClassifier.valid_channels(raw)      # same rule the classifier applies online
    print(f"\n  {'通道':<6}{'std (uV)':>12}{'ptp (uV)':>14}   狀態")
    for name, sd, pp, ok in zip(src.ch_names, x.std(axis=1), np.ptp(x, axis=1), good):
        print(f"  {name:<6}{sd:12.1f}{pp:14.1f}   {'好' if ok else '壞'}")
    ctx["good_channels"] = [n for n, ok in zip(src.ch_names, good) if ok]

    prof = load_profile(args.subject)
    if args.mode == "hybrid":   # clench needs >= 2 usable channels; blink turns Fp1; mode B SSVEP's
        if args.turns == "ssvep":
            need_ch = list(prof["channels"])
        elif turns_by(prof["hybrid"]) == "blink":
            need_ch = [prof["hybrid"]["blink_channel"]]
        elif turns_by(prof["hybrid"]) == "mixed":          # blinks on Fp1, alpha on O1 / O2
            need_ch = [prof["hybrid"]["blink_channel"]] + list(prof["hybrid"].get("alpha_channels", ["O1", "O2"]))
        else:
            need_ch = []                       # clench combos: any 2 good channels (Fp1 not needed)
        if len(ctx["good_channels"]) < 2:
            print("\n  [警告] 可用通道少於 2 個，咬牙偵測需要至少 2 個通道一致。")
    else:
        need_ch = prof["channels"]
    bad = [c for c in need_ch if c not in ctx["good_channels"]]
    if bad:
        print("\n" + "!" * 64)
        print(f"  [警告] 需要的通道 {', '.join(bad)} 是壞的！")
        print("  -> 補導電膠、壓緊電極、檢查參考/接地電極，再重做這一步。")
        print("!" * 64)
        if ask("  要繼續嗎？ y = 仍繼續、Enter = 停下來（修好後用 --from check 重做）： ", args) != "y" \
                and not args.yes:
            raise Quit()
    elif need_ch:
        print(f"\n  [OK] 需要的通道 {', '.join(need_ch)} 都正常。")
    elif len(ctx["good_channels"]) >= 2:
        print(f"\n  [OK] 好通道 {len(ctx['good_channels'])} 個（咬牙需要 ≥ 2 個；不需要 Fp1）。")
    return True


# ---------------------------------------------------------------- step 2
def hybrid_argv(args):
    argv = ["--subject", args.subject]
    if args.stream:
        argv += ["--stream", args.stream]
    if args.mock_eeg:
        argv.append("--mock-eeg")
    if args.mock_eeg or args.yes:
        argv.append("--autostart")
    if args.windowed:
        argv.append("--windowed")
    return argv


def step_record_hybrid(args, ctx) -> bool:
    by = turns_by(load_profile(args.subject)["hybrid"])
    if by == "mixed":
        print("  約 4 分鐘：放鬆 20 秒 → 咬一下 ×5 → 咬兩下 ×5 → 眨兩下 ×5 → 閉眼放鬆到嗶聲（3.5 秒）×5 → 咬住 2 秒 ×3 → "
              "自然眨眼 30 秒 → 念數字／吞口水 30 秒（依畫面提示，嗶聲時做）。")
    elif by == "clench":
        print("  約 2.5 分鐘：放鬆 20 秒 → 咬一下 ×5 → 咬兩下 ×5 → 咬三下 ×5 → 咬住 2 秒 ×3 → 念數字／吞口水 30 秒"
              "（依畫面提示，嗶聲時做；咬一下要短，約 0.5 秒）。")
    else:
        print("  約 2 分鐘：放鬆 20 秒 → 咬牙 ×5 → 眨兩下 ×5 → 閉眼 1 秒（長眨眼）×5 → 自然眨眼 30 秒（依畫面提示，嗶聲時做）。")
    print("  錄完會直接算門檻並存設定檔。")
    before = latest_recording(args.subject, hybrid=True)
    code = run_module("hybrid_calibrate", *hybrid_argv(args))
    rec = latest_recording(args.subject, hybrid=True)
    if code != 0 or rec is None or rec == before:
        print(f"  [錯誤] 錄製／校正沒有完成（exit {code}）。")
        return False
    ctx["recording"], ctx["calibrated"] = rec, True
    return summarize_hybrid(rec)


def summarize_hybrid(rec) -> bool:
    rep_path = Path(rec).with_name(Path(rec).stem + "_calib.json")
    if not rep_path.exists():
        print("  [錯誤] 沒有校正報告。")
        return False
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    hp, chk = rep["hybrid"], rep["check"]
    weakest = min(rep['clench_levels'] or [float('nan')])
    print("\n" + "-" * 64 + "\n  混合式校正摘要")
    if rep.get("turns_by") == "mixed":
        talk = f"、說話 {rep['talk_uv']:.1f}" if rep.get("talk_uv") is not None else ""
        a = rep.get("alpha") or {}
        print(f"  咬牙門檻 {hp['clench_uv']:.1f} uV（靜止 {rep['relax_uv']:.1f}{talk}、最弱咬牙 {weakest:.1f}）；"
              f"連咬間隔 ≤ {hp['clench_combo_gap_s']:.2f} 秒；眨眼門檻 {hp['blink_uv']:.0f} uV；"
              f"連眨間隔 ≤ {hp['combo_gap_s']:.2f} 秒")
        if a:
            print(f"  alpha 門檻 {hp['alpha_ratio']:.2f}（閉眼中位數 {a['closed_median']:.2f}、睜眼 99% {a['open_p99']:.2f}）")
        kinds = ("clench", "clench2", "blink2", "alpha", "hold")
    elif rep.get("turns_by") == "clench":
        talk = f"、說話 {rep['talk_uv']:.1f}" if rep.get("talk_uv") is not None else ""
        print(f"  咬牙門檻 {hp['clench_uv']:.1f} uV（靜止 {rep['relax_uv']:.1f}{talk}、最弱咬牙 {weakest:.1f}）；"
              f"連咬間隔 ≤ {hp['clench_combo_gap_s']:.2f} 秒")
        kinds = ("clench", "clench2", "clench3", "hold")
    else:
        print(f"  咬牙門檻 {hp['clench_uv']:.1f} uV（靜止 {rep['noise_uv']:.1f}、最弱咬牙 {weakest:.1f}）；"
              f"眨眼門檻 {hp['blink_uv']:.0f} uV；連眨間隔 ≤ {hp['combo_gap_s']:.2f} 秒")
        kinds = ("clench", "blink2", "blink3", "blink_long")
    for k in kinds:
        if k not in chk:
            continue
        r = chk[k]
        label = "pause" if k == "hold" else (active_actions(hp).get(k) or '-')
        print(f"  {k:>10} → {label:>7}：{r['hit']}/{r['trials']} 偵測到、錯 {r['wrong']}")
    print(f"  非指令時段誤觸 {chk['false']['count']} 次 / {chk['false']['seconds']:.0f} 秒")
    print("  [OK] 可以試車。" if rep["ok"] else
          "  [未達標] 建議重錄：咬牙用力一點、短而明確、每組之間停 1 秒；檢查電極與參考電極接觸。")
    print("-" * 64)
    return True


def step_record(args, ctx) -> bool:
    if args.mode == "hybrid":
        return step_record_hybrid(args, ctx)
    prof = load_profile(args.subject)
    labels, freqs = ordered_freqs(prof)
    if args.freqs:
        freqs = [float(v) for v in args.freqs.split(",")]
    plan = build_plan(labels, REC["reps"], REC["cue"], REC["stim"], REC["rest"], REC["eyes_blocks"],
                      REC["eyes"], REC["idle_per_block"])
    total = sum(d for *_, d in plan)
    print(f"  頻率：" + "、".join(f"{lb} {f:g} Hz" for lb, f in zip(labels, freqs)))
    print(f"  約 {total / 60:.1f} 分鐘（{len(plan)} 段）。操作人：坐穩、下巴放鬆、依畫面提示注視紅框；"
          f"休息時才眨眼。")
    if not (args.mock_eeg or args.yes):
        print("  視窗出現後按 SPACE 開始；中途 ESC 可中止（已錄部分仍會存檔）。")
    argv = ["--subject", args.subject]
    for k, v in REC.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    if args.freqs:
        argv += ["--freqs", args.freqs]
    if args.stream:
        argv += ["--stream", args.stream]
    if args.mock_eeg:
        argv.append("--mock-eeg")
    if args.mock_eeg or args.yes:
        argv.append("--autostart")
    if args.windowed:
        argv.append("--windowed")
    before = latest_recording(args.subject)
    code = run_module("record_session", *argv)
    rec = latest_recording(args.subject)
    if code != 0 or rec is None or rec == before:
        print(f"  [錯誤] 錄製沒有產生新檔（exit {code}）。")
        return False
    ctx["recording"] = rec
    print(f"  [OK] 錄製檔：{rec}")
    return True


# ---------------------------------------------------------------- step 3
def step_calibrate(args, ctx) -> bool:
    if args.mode == "hybrid":
        if ctx.get("calibrated"):
            print("  錄製步驟已經算好門檻並存檔，不用再做。")
            return True
        rec = Path(args.recording) if args.recording else latest_recording(args.subject, hybrid=True)
        if rec is None or not Path(rec).exists():
            print(f"  [錯誤] 找不到 {args.subject} 的混合式錄製檔（final/recordings/{args.subject}_hybrid_*.npz）。")
            return False
        code = run_module("hybrid_calibrate", "--subject", args.subject, "--recording", str(rec))
        return code == 0 and summarize_hybrid(rec)
    rec = Path(args.recording) if args.recording else ctx.get("recording") or latest_recording(args.subject)
    if rec is None or not Path(rec).exists():
        print(f"  [錯誤] 找不到 {args.subject} 的錄製檔（final/recordings/{args.subject}_*.npz）；"
              f"先做「錄製」或用 --recording 指定。")
        return False
    print(f"  錄製檔：{rec}")
    code = run_module("calibrate", str(rec), "--subject", args.subject)
    rep_path = Path(rec).with_name(Path(rec).stem + "_calib.json")
    if code != 0 or not rep_path.exists():
        print(f"  [錯誤] 校正失敗（exit {code}），見上方訊息。")
        return False
    summarize(json.loads(rep_path.read_text(encoding="utf-8")))
    return True


def summarize(rep: dict):
    r = rep["rule"]
    ok_acc = rep.get("accuracy", 1.0) >= rep.get("target_acc", 0.0)
    ok = r.get("tier", 0) == 2 and ok_acc
    print("\n" + "-" * 64 + "\n  校正摘要")
    print(f"  視窗 {rep['window_s']:g} 秒（{'FBCCA' if rep['fbcca'] else 'CCA'}），"
          f"離線正確率 {rep.get('accuracy', float('nan')) * 100:.0f}%")
    print(f"  規則：門檻 {r['threshold']:.4f}、差距 {r['margin']:.3f}、連續 {r['votes']} 票")
    print("  各方向正確步數/分：" + "、".join(f"{lb} {v:.1f}" for lb, v in r["correct_per_min_by_class"].items())
          + f"（目標每個 ≥ {rep.get('min_steps', 0):g}）")
    print(f"  誤觸：注視中央 {r['idle_fp']} 次 / {r['idle_eval_s']:.0f} 秒（{r['idle_fp_per_min']:.2f}/分），"
          f"閉眼 {r['closed_fp']} 次；錯誤指令 {r['wrong_ratio'] * 100:.0f}%")
    if ok:
        print("  [OK] 達標，可以試車。")
    else:
        why = []
        if not ok_acc:
            why.append("離線正確率低於目標")
        if r.get("tier", 0) == 0:
            why.append("誤觸/錯誤超過上限")
        elif r.get("tier", 0) == 1:
            weakest = min(r["correct_per_min_by_class"], key=r["correct_per_min_by_class"].get)
            why.append(f"最弱方向（{weakest}）步數不足")
        print(f"  [未達標] {'；'.join(why)}。")
        print("  建議：換頻率或重錄（例如 --freqs 8,12,15 或 12,15,20；先檢查 O1/O2/Pz 接觸）。")
    print("-" * 64)


# ---------------------------------------------------------------- step 4
def step_verify(args, ctx) -> bool:
    argv = ["--mode", args.mode, "--profile", args.subject]
    if args.mode == "hybrid":
        argv += ["--turns", args.turns]
        by = "ssvep" if args.turns == "ssvep" else turns_by(load_profile(args.subject)["hybrid"])
        what = {"clench": "咬一下／咬兩下／咬三下", "mixed": "咬一下／咬兩下／眨兩下／閉眼"}.get(by, "咬牙／眨兩下／長眨眼")
        print(f"  約 3 分鐘：{what}各 5 次（嗶聲後 5 秒內做一次），再測放鬆、說話、吞口水、轉頭的誤觸。")
    else:
        print("  約 4 分鐘：依紅框注視 LEFT／FORWARD／RIGHT 各 5 次（每次 8 秒），注視中央 30 秒 ×2，閉眼 10 秒。")
    print("  車不會動；每一步都和提示比對，最後印出命中率、錯誤、誤觸、延遲。")
    if args.stream:
        argv += ["--stream", args.stream]
    if args.mock_eeg:
        argv.append("--mock-eeg")
    if args.mock_eeg or args.yes:
        argv.append("--autostart")
    else:
        print("  視窗出現後按 SPACE 開始；ESC 可提早結束（已做的部分照樣計分）。")
    if args.windowed:
        argv.append("--windowed")
    pattern = f"check_{args.subject}_{args.mode}_*.json"
    before = set(LOG_DIR.glob(pattern))
    code = run_module("online_check", *argv)
    new = sorted(set(LOG_DIR.glob(pattern)) - before, key=lambda q: q.stat().st_mtime)
    if code != 0 or not new:
        print(f"  [錯誤] 驗證沒有完成（exit {code}）。")
        return False
    rep = json.loads(new[-1].read_text(encoding="utf-8"))
    print("\n" + "-" * 64 + "\n  驗證結果：" + rep["summary_line"])
    if not rep["summary"]["ready"]:
        print("  建議：" + ("咬牙用力、短而明確、每組之間停 1 秒，重做混合式錄製。" if args.mode == "hybrid" else
                         "換頻率重錄（--freqs 8,12,15 或 12,15,20）、檢查 O1/O2/Pz；或改用混合式備案。"))
    print(f"  詳細：{new[-1]}")
    print("-" * 64)
    return True


# ---------------------------------------------------------------- step 5
def step_drive(args, ctx) -> bool:
    base = ["--profile", args.subject]
    module = "hybrid_car" if args.mode == "hybrid" else "ssvep_car"
    if args.mode == "hybrid":
        base += ["--turns", args.turns]
    if args.mock_eeg:
        base.append("--mock-eeg")
    if args.windowed:
        base.append("--windowed")
    if args.stream:
        base += ["--stream", args.stream]
    if args.drive_s:
        base += ["--duration", str(args.drive_s)]
    print("  車子視窗：SPACE 啟動/停止（ARMED 才會動），ESC 結束。")
    car = "sim" if args.mock_car else args.car
    while True:
        if car == "ask":
            ans = ask("  Enter = 先用模擬車、r = 接真車、s = 結束試車、q = 離開： ", args)
            if ans == "s":
                return True
            mode = "real" if ans == "r" else "sim"
        else:
            mode = car
        if mode == "sim":
            code = run_module(module, *base, "--mock-car", "--sim")
        else:
            code = run_module(module, *base, "--car-name", args.car_name, "--bt-reset", args.bt_reset,
                              *(["--allow-no-echo"] if args.allow_no_echo else []),
                              *(["--port", args.port] if args.port else []))
        if code != 0:
            print(f"  [錯誤] {module} 結束碼 {code}；若是車子連不上，確認藍牙已配對、車名（--car-name）或 COM port（--port）正確。")
        if car != "ask" or args.yes:
            return code == 0
        car = "ask"


RUN = {"check": step_check, "record": step_record, "calibrate": step_calibrate, "verify": step_verify,
       "drive": step_drive}


def main():
    p = argparse.ArgumentParser(description="Lab day: check -> record -> calibrate -> verify -> drive")
    p.add_argument("--subject", required=True, help="Operator name (profile final/profiles/<subject>.json)")
    p.add_argument("--mode", choices=("ssvep", "hybrid"), default="hybrid",
                   help="hybrid (default since 12/11: jaw clench combos) or ssvep")
    p.add_argument("--turns", choices=("blink", "ssvep"), default="blink",
                   help="Hybrid only: 'blink' = turn by the profile's turns_by (clench or blink combos, default); "
                        "'ssvep' = SSVEP turns (mode B)")
    p.add_argument("--from", dest="start", choices=STEPS, default="check", help="Start at this step")
    p.add_argument("--recording", default=None, help="Recording to calibrate (default: newest of the subject)")
    p.add_argument("--freqs", default=None, help="Record with these frequencies left,forward,right, e.g. 8,12,15")
    p.add_argument("--stream", default=None, help="LSL stream name keyword, e.g. Cygnus")
    p.add_argument("--port", default=None, help="Car serial port, e.g. COM7 (default: find --car-name, then scan)")
    p.add_argument("--car-name", default=CAR_NAME, help=f"Bluetooth name of the car (default {CAR_NAME})")
    p.add_argument("--allow-no-echo", action="store_true",
                   help="Allow arming although the car never answered (a lost link then cannot be detected)")
    p.add_argument("--bt-reset", choices=("auto", "off"), default="auto",
                   help="auto (default): after 3 failed reconnect rounds turn Windows Bluetooth off and on")
    p.add_argument("--car", choices=("ask", "sim", "real"), default="ask",
                   help="Test drive with the simulated car, the real car, or ask (default)")
    p.add_argument("--mock-eeg", action="store_true", help="Synthetic EEG (no headset)")
    p.add_argument("--mock-car", action="store_true", help="No car (test drive on the simulated car only)")
    p.add_argument("--windowed", action="store_true", help="Windows instead of full screen")
    p.add_argument("--yes", action="store_true", help="Answer every prompt with Enter (unattended test)")
    p.add_argument("--drive-s", type=float, default=0.0, help="End the test drive after this many s (0 = ESC)")
    args = p.parse_args()

    todo = STEPS[STEPS.index(args.start):]
    if args.mode == "hybrid":
        TITLES.update(record="錄製＋校正（咬牙組合，約 2.5 分鐘）", calibrate="校正（用既有混合式錄製重算）")
    print(f"[lab_day] 操作人 {args.subject}；步驟：" + " -> ".join(TITLES[s] for s in todo))
    print("每步開始前：Enter = 執行、s = 跳過、q = 離開。")
    print("[lab_day] 目前轉彎設定（profile；調整用 step_test）：" + turn_settings(load_profile(args.subject)))
    ctx = {}
    try:
        for step in todo:
            header(STEPS.index(step), step)
            if ask("Enter 開始 / s 跳過 / q 離開： ", args) == "s":
                print("  （跳過）")
                continue
            if not RUN[step](args, ctx):
                if args.yes:                       # unattended: never continue past a failure
                    raise Quit()
                if ask("  這一步沒有成功。Enter = 仍繼續下一步、q = 離開： ", args) != "":
                    raise Quit()
    except Quit:
        print("\n[lab_day] 離開。之後可用 --from <步驟> 接著做：" + " / ".join(STEPS))
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[lab_day] 中斷。")
        sys.exit(1)
    car = f"hybrid_car --profile {args.subject}" + (" --turns ssvep" if args.turns == "ssvep" else "") \
        if args.mode == "hybrid" \
        else f"ssvep_car --profile {args.subject}"
    print(f"\n[lab_day] 完成。開車：python -m final.{car}")


if __name__ == "__main__":
    main()
