"""下載 Paderborn University Bearing Dataset（KAt-DataCenter）精簡子集。

預設只下載少數健康基準與真實疲勞損壞軸承（各數顆），避免一次下載完整資料集占用過大空間。
下載檔案存放於 data/raw/paderborn/（已在 .gitignore 忽略）。

用法：
  python scripts/download_paderborn.py              # 下載預設子集 .rar 檔
  python scripts/download_paderborn.py --extract    # 下載並嘗試解壓縮（需系統有 7z / unrar / patool）
  python scripts/download_paderborn.py --dry-run    # 僅列出將下載的檔案與網址
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import urllib.error
import urllib.request

# 預設最小子集：2 顆健康基準 + 4 顆加速壽命真實損壞（2 外環 + 2 內環）
DEFAULT_BEARINGS = ["K001", "K002", "KA04", "KA15", "KI04", "KI16"]

URL_TEMPLATES = [
    "https://groups.uni-paderborn.de/kat/BearingDataCenter/{code}.rar",
    "https://zenodo.org/records/15845309/files/{code}.rar?download=1",
]


def download_file(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "motor-anomaly-safety-switching/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        total = resp.headers.get("Content-Length")
        total_mb = f"{int(total) / (1024 * 1024):.1f} MB" if total else "未知大小"
        print(f"  下載中：{url}（{total_mb}）-> {dest}")
        shutil.copyfileobj(resp, f)


def extract_rar(rar_path: str, out_dir: str) -> bool:
    """嘗試使用系統上的 7z / unrar / patool 解壓縮 .rar 檔。"""
    seven_z = shutil.which("7z") or shutil.which("7za")
    if seven_z:
        subprocess.run([seven_z, "x", "-y", f"-o{out_dir}", rar_path], check=True)
        return True
    unrar = shutil.which("unrar")
    if unrar:
        subprocess.run([unrar, "x", "-o+", rar_path, out_dir], check=True)
        return True
    try:
        import patoolib  # type: ignore

        patoolib.extract_archive(rar_path, outdir=out_dir, verbosity=-1)
        return True
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="下載 Paderborn 公開軸承資料集子集")
    ap.add_argument("--bearings", nargs="+", default=DEFAULT_BEARINGS, help="要下載的軸承代號清單")
    ap.add_argument("--out", default=os.path.join("data", "raw", "paderborn"), help="輸出資料夾")
    ap.add_argument("--extract", action="store_true", help="下載後自動解壓縮 .rar")
    ap.add_argument("--dry-run", action="store_true", help="只印出下載計畫，不實際連線")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for code in args.bearings:
        rar_path = os.path.join(args.out, f"{code}.rar")
        if args.dry_run:
            print(f"[DRY-RUN] {code} -> {rar_path}")
            for tpl in URL_TEMPLATES:
                print(f"    來源候選：{tpl.format(code=code)}")
            continue

        if os.path.exists(rar_path) and os.path.getsize(rar_path) > 0:
            print(f"[略過] 已存在：{rar_path}")
        else:
            downloaded = False
            for tpl in URL_TEMPLATES:
                url = tpl.format(code=code)
                try:
                    download_file(url, rar_path)
                    downloaded = True
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    print(f"  [失敗] {url}：{exc}")
            if not downloaded:
                raise RuntimeError(f"無法下載 {code}.rar，請檢查網路或手動下載後放入 {args.out}")

        if args.extract:
            target_dir = os.path.join(args.out, code)
            os.makedirs(target_dir, exist_ok=True)
            ok = extract_rar(rar_path, target_dir)
            if ok:
                print(f"  已解壓至：{target_dir}")
            else:
                print(
                    f"  [提示] 未偵測到 7z / unrar / patool，無法自動解壓 {rar_path}。"
                    f"請手動解壓縮至 {target_dir}。"
                )


if __name__ == "__main__":
    main()
