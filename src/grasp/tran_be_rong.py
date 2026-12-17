"""Đánh giá OFFLINE trần bề rộng dọc đường khép (đề xuất ở `CHAN_DOAN_L2.md` §5 mục 2 của
`supervisor/eval/tich_hop/nen/`).

Không cài vào server: hợp đồng 0.2.5 KHÔNG có trần này (TOOL_CONTRACT §12.1, Q42). Module này chỉ đọc các
lần đã chạy và đếm xem mỗi mức trần (bề rộng của vật dọc đường khép ≥ trần thì loại grasp) sẽ loại bao nhiêu
lần thành công và bao nhiêu lần thất bại. Không cần Isaac Sim, không ghi gì vào `supervisor/runs`.

Tập dữ liệu (chai mù tạt):
- 44 lần chẩn đoán (`runs/NEN/chan_doan_L2/<điều kiện>/L*_NN`, một lượt gắp mỗi lần): thành công =
  `nhat_duoc`.
- 137 lần cũ (NEN + I5, cùng cách chọn với `phan_tich_L2.py`: lần thử ĐẦU đã tới `execute_plan`, có
  `holding`): thành công = `holding` của `execute_plan` đầu tiên.

Grasp được xét là grasp đã thực thi (`T_base_hand_goal` của plan mà `execute_plan` đầu tiên chạy). Các cách
ước lượng bề rộng của vật dọc đường khép (trục Y của `panda_hand`):
- `width_m`: ước lượng hiện có của server (điểm trong hộp quét lúc mở, theo trục khép; tối đa 0,08). Grasp
  đã giữ luôn có `width_m` < 0,075 (bước 5 của §12.1), nên trần 0,075 và 0,078 theo nó không loại thêm gì.
- `dam_diem`: bề rộng đám điểm dọc đường khép trong dải ngón (|x|, |z| ≤ 9 mm quanh TCP, khung tay), không
  giới hạn 0,08. Server tính được.
- `hoan_chinh`: hoàn chỉnh thô theo tia nhìn: chiều sâu dọc tia nhìn ngang = max(độ sâu thấy được, bề ngang
  thấy được vuông góc tia), rồi chiếu hộp (sâu, ngang, cao) lên trục khép. Server tính được.
- `hop_that`: hộp thật của chai (pose ground truth trong `gt/gt_dau.json`) chiếu lên trục khép. Chỉ để
  tham chiếu (oracle): agent không có ground truth; thân chai bo tròn nên hộp là cận trên.
- `khe_do_duoc`: khe ngón đo được sau khi đóng (`grasp_check.gap_after_close_m`). Giữ được thì đó là bề
  rộng thật chỗ ngón kẹp; chai đổ thì khe gần 0. Đo SAU khi gắp, không làm bộ lọc được: chỉ để tham chiếu.
Phần thứ hai (`ung_vien_g1`): với 15 lần `g1_top_doc_tia`, trần áp TRƯỚC khi xếp (như một bước của chuỗi
lọc) còn lại bao nhiêu grasp đã giữ, và bao nhiêu grasp khép dọc tia nhìn (closing_view_cos ≥ 0,9).

Dùng: uv run python -m franka_grasp.tran_be_rong [--json <file>]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from grasp.contract_rt import closing_view_cos

PROJECT = Path(__file__).resolve().parents[3]
RUNS = PROJECT / "supervisor" / "runs"
VAT = "mustard_bottle"
TCP_Z = 0.1034
NUA_DAI = 0.009  # nửa bề ngang ngón / nửa chiều sâu hộp quét (extents_open 0,018)
TRAN = (0.070, 0.075, 0.078)  # mức trần đề xuất: < 0,08 (độ mở tối đa) trừ một lề
UOC_LUONG = ("width_m", "dam_diem", "hoan_chinh", "hop_that", "khe_do_duoc")
DOC_TIA = 0.9  # closing_view_cos từ mức này: "khép dọc tia nhìn"


def be_rong_hop(R_obj: np.ndarray, size: Iterable[float], k: np.ndarray) -> float:
    """Bề rộng của hộp (trục cột của `R_obj`, kích thước `size`) chiếu lên phương `k`: Σ |k·a_i|·size_i."""
    k = np.asarray(k, float) / np.linalg.norm(k)
    return float(sum(abs(float(k @ R_obj[:, i])) * s for i, s in enumerate(size)))


def tcp_cua(T_hand: np.ndarray) -> np.ndarray:
    return T_hand[:3, 3] + T_hand[:3, 2] * TCP_Z


def be_rong_dam_diem(points: np.ndarray, T_hand: np.ndarray, min_points: int = 10) -> float | None:
    """Bề rộng đám điểm dọc trục khép (Y của tay) trong dải ngón |x|, |z| ≤ 9 mm quanh TCP; dưới 10 điểm
    → None."""
    p = (np.asarray(points, float) - tcp_cua(T_hand)) @ T_hand[:3, :3]
    sel = p[(np.abs(p[:, 0]) <= NUA_DAI) & (np.abs(p[:, 2]) <= NUA_DAI), 1]
    return float(sel.max() - sel.min()) if len(sel) >= min_points else None


def be_rong_hoan_chinh(points: np.ndarray, T_hand: np.ndarray, cam_xyz: np.ndarray) -> float:
    """Hoàn chỉnh thô theo tia nhìn ngang (camera → tâm đám điểm): sâu = max(sâu thấy được, ngang thấy được),
    rồi chiếu hộp (sâu dọc tia, ngang vuông góc tia, cao) lên trục khép."""
    P = np.asarray(points, float)
    r = P.mean(0) - np.asarray(cam_xyz, float)
    r[2] = 0.0
    r /= np.linalg.norm(r)
    q = np.array([-r[1], r[0], 0.0])
    z = np.array([0.0, 0.0, 1.0])
    ext = [float(np.ptp(P @ a)) for a in (r, q, z)]
    sau, ngang, cao = max(ext[0], ext[1]), ext[1], ext[2]
    return be_rong_hop(np.column_stack([r, q, z]), (sau, ngang, cao), T_hand[:3, 1])


# ----------------------------------------------------------------------------- đọc các lần đã chạy
def doc_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cac_lan() -> list[tuple[str, Path]]:
    """(nhóm, thư mục) theo đúng cách chọn của `phan_tich_L2.cac_lan()`, bỏ `I/i5_top` (không có gt/)."""
    out = [
        (f"NEN/{d.parent.name}", d)
        for d in sorted(RUNS.glob("NEN/*/L[0-3]_[0-9][0-9]"))
        if not d.parent.name.startswith("_")
    ]
    for d in sorted(RUNS.glob("I5/I5_L*_mu_tat/b[01]_*")):
        if d.is_dir() and "do_dang" not in d.name:
            out.append((f"I5/{d.name.rsplit('_', 1)[0]}", d))
    out += [
        (f"chan_doan_L2/{d.parent.name}", d)
        for d in sorted(RUNS.glob("NEN/chan_doan_L2/*/L[0-3]_[0-9][0-9]"))
    ]
    return out


def mot_lan(nhom: str, d: Path) -> dict[str, Any] | None:
    """Một dòng cho lần chạy `d`; None nếu không có gt của chai."""
    gt = d / "gt" / "gt_dau.json"
    if not gt.exists():
        return None
    ob = json.loads(gt.read_text()).get("gt_state", {}).get("objects", {}).get(VAT)
    if ob is None:
        return None
    run = d / "run"
    r = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    row: dict[str, Any] = {"nhom": nhom, "lan": str(d.relative_to(RUNS)), "bo_cuc": d.name[:2]}
    row["chan_doan"] = nhom.startswith("chan_doan_L2")
    if row["chan_doan"]:
        row["bo_cuc"] = r.get("layout", row["bo_cuc"])
    else:
        row["bo_cuc"] = next((L for L in ("L0", "L1", "L2", "L3") if L in str(d.relative_to(RUNS))), "?")
    row["nhat_duoc"] = (r.get("cham") or r).get("nhat_duoc")
    log = doc_jsonl(run / "tool_log.jsonl")
    ex = next(
        (e for e in log if e["tool"] == "execute_plan" and (e.get("data") or {}).get("plan_kind") == "grasp"),
        None,
    )
    if ex is None:
        loi = next((e for e in log if not e.get("ok")), None)
        row["dung_o"] = f"{loi['tool']}: {loi.get('code')}" if loi else "không tới execute_plan"
        return row
    gc = (ex.get("data") or {}).get("grasp_check") or {}
    row["holding"], row["khe_do_duoc"] = gc.get("holding"), gc.get("gap_after_close_m")
    plan = run / (ex.get("input") or {}).get("plan_id", "")
    meta = json.loads((plan / "meta.json").read_text())
    T = np.asarray(meta["T_base_hand_goal"], float)
    g = run / meta["parents"][0]
    cloud = run / json.loads((g / "meta.json").read_text())["parents"][0]
    obs = run / json.loads((cloud / "meta.json").read_text())["parents"][0]
    while not obs.name.startswith("obs_"):  # cloud → mask → obj → obs
        obs = run / json.loads((obs / "meta.json").read_text())["parents"][0]
    cam = np.asarray(json.loads((obs / "camera.json").read_text())["T_base_cam"], float)[:3, 3]
    pts = np.load(cloud / "points.npy")
    To = np.asarray(ob["T_base_obj"], float)
    row["approach"] = meta.get("approach")
    row["width_m"] = meta.get("width_m")
    row["dam_diem"] = be_rong_dam_diem(pts, T)
    row["hoan_chinh"] = be_rong_hoan_chinh(pts, T, cam)
    row["hop_that"] = be_rong_hop(To[:3, :3], ob["size_m"], T[:3, 1])
    row["cos_tia"] = closing_view_cos(T, cam)
    row["thanh_cong"] = bool(row["nhat_duoc"]) if row["chan_doan"] else bool(row["holding"])
    row["grasps"] = g.name
    return row


def loai(row: dict[str, Any], uoc: str, tran: float) -> bool:
    """Trần `tran` theo ước lượng `uoc` có loại grasp đã thực thi của lần này không (None: giữ, như
    width_m)."""
    v = row.get(uoc)
    return v is not None and v >= tran


def bang(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Theo từng ước lượng × mức trần: số lần thành công / thất bại bị loại, tách L2."""
    out: dict[str, Any] = {"so_lan": len(rows), "thanh_cong": sum(r["thanh_cong"] for r in rows)}
    for uoc in UOC_LUONG:
        for tran in TRAN:
            bi = [r for r in rows if loai(r, uoc, tran)]
            con = [r for r in rows if not loai(r, uoc, tran)]
            out[f"{uoc}@{tran:.3f}"] = {
                "loai_thanh_cong": sum(r["thanh_cong"] for r in bi),
                "loai_that_bai": sum(not r["thanh_cong"] for r in bi),
                "loai_thanh_cong_L2": sum(r["thanh_cong"] and r["bo_cuc"] == "L2" for r in bi),
                "con_lai": len(con),
                "con_lai_thanh_cong": sum(r["thanh_cong"] for r in con),
            }
    return out


def ung_vien_g1(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Với mỗi lần `g1_top_doc_tia`: trần áp lên MỌI grasp đã giữ của handle (trước khi xếp) còn lại bao
    nhiêu, và bao nhiêu trong số còn lại khép dọc tia nhìn (cos ≥ 0,9), theo `hoan_chinh` (server tính được)
    và `hop_that` (tham chiếu)."""
    out = []
    for r in rows:
        if not r["nhom"].endswith("g1_top_doc_tia") or "dung_o" in r:
            continue
        run = RUNS / r["lan"] / "run"
        g = run / r["grasps"]
        cloud = run / json.loads((g / "meta.json").read_text())["parents"][0]
        obs = cloud
        while not obs.name.startswith("obs_"):
            obs = run / json.loads((obs / "meta.json").read_text())["parents"][0]
        cam = np.asarray(json.loads((obs / "camera.json").read_text())["T_base_cam"], float)[:3, 3]
        pts = np.load(cloud / "points.npy")
        ob = json.loads((RUNS / r["lan"] / "gt" / "gt_dau.json").read_text())["gt_state"]["objects"][VAT]
        To = np.asarray(ob["T_base_obj"], float)
        poses = np.load(g / "tool_poses.npy")
        cos = np.array([closing_view_cos(T, cam) for T in poses])
        uoc = {
            "hoan_chinh": np.array([be_rong_hoan_chinh(pts, T, cam) for T in poses]),
            "hop_that": np.array([be_rong_hop(To[:3, :3], ob["size_m"], T[:3, 1]) for T in poses]),
        }
        row = {"lan": r["lan"], "bo_cuc": r["bo_cuc"], "thanh_cong": r["thanh_cong"], "so_grasp": len(poses),
               "doc_tia": int(np.sum(cos >= DOC_TIA))}  # fmt: skip
        for ten, w in uoc.items():
            for tran in TRAN:
                con = w < tran
                row[f"{ten}@{tran:.3f}"] = {
                    "con": int(con.sum()),
                    "con_doc_tia": int(np.sum(con & (cos >= DOC_TIA))),
                }
        out.append(row)
    return out


def tat_ca() -> list[dict[str, Any]]:
    return [x for x in (mot_lan(n, d) for n, d in cac_lan()) if x]


def tong_hop(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cd = [r for r in rows if r["chan_doan"]]
    cu = [r for r in rows if not r["chan_doan"] and r.get("holding") is not None]
    cd_ex = [r for r in cd if "dung_o" not in r]
    g = [r for r in cd_ex if r["nhom"].split("/")[1].startswith("g")]
    h = [r for r in cd_ex if r["nhom"].split("/")[1].startswith("h")]
    g1 = [r for r in g if r["nhom"].endswith("g1_top_doc_tia")]
    return {
        "chan_doan_tong": len(cd),
        "chan_doan_khong_toi_execute": sorted(r["lan"] for r in cd if "dung_o" in r),
        "chan_doan_g": bang(g),
        "chan_doan_h": bang(h),
        "chan_doan_g1": bang(g1),
        "cu_137": bang(cu),
        "ung_vien_g1": ung_vien_g1(rows),
    }


def in_bang(t: dict[str, Any]) -> str:
    lines = []
    for khoa in ("chan_doan_g", "chan_doan_h", "cu_137"):
        b = t[khoa]
        lines.append(
            f"{khoa}: {b['so_lan']} lần, {b['thanh_cong']} thành công. Bị loại (thành công / thất bại):"
        )
        for uoc in UOC_LUONG:
            cells = [
                f"{tran:.3f}: {b[f'{uoc}@{tran:.3f}']['loai_thanh_cong']:2d} / "
                f"{b[f'{uoc}@{tran:.3f}']['loai_that_bai']:2d}"
                for tran in TRAN
            ]
            lines.append(f"  {uoc:11s} " + "   ".join(cells))
    lines.append("g1_top_doc_tia, grasp còn lại sau trần (dọc tia nhìn còn lại / tổng còn lại), từng lần:")
    for r in t["ung_vien_g1"]:
        cells = []
        for ten in ("hoan_chinh", "hop_that"):
            for tran in TRAN:
                o = r[f"{ten}@{tran:.3f}"]
                cells.append(f"{ten[:6]}@{tran:.3f} {o['con_doc_tia']:2d}/{o['con']:2d}")
        lines.append(f"  {r['lan'].split('/')[-1]} ({r['doc_tia']:2d}/{r['so_grasp']:2d}) " + " ".join(cells))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, help="ghi mọi dòng + bảng ra file JSON")
    args = ap.parse_args(argv)
    rows = tat_ca()
    t = tong_hop(rows)
    print(in_bang(t))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"tong_hop": t, "cac_lan": rows}, ensure_ascii=False, indent=1) + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
