"use client";

// Tab "Hiệu suất": người xem đa số không rành các thước đo định lượng (Rank IC, Sharpe...) - ngoài
// bảng số liệu gốc (giữ nguyên, cho người muốn xem chi tiết), thêm MỘT lớp diễn giải ngôn ngữ tự
// nhiên phía trên (so sánh A1 với B0 - thị trường) và tooltip giải thích từng cột, để người dùng
// phổ thông vẫn hiểu được các con số đang nói lên điều gì mà không cần biết thuật ngữ tài chính định
// lượng trước đó.
import {
  AlertTriangle,
  CalendarClock,
  ChevronDown,
  Info,
  ListChecks,
  Scale,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import { useEffect, useState } from "react";

import { PillSelect } from "@/components/PillSelect";
import { useNgonNgu } from "@/components/shell/LanguageContext";
import { LoadingState } from "@/components/shell/LoadingState";
import { Tooltip } from "@/components/shell/Tooltip";
import { layKetQua } from "@/lib/api";
import {
  H_HOP_LE,
  K_HOP_LE,
  MUC_CHI_PHI_HOP_LE,
  isLoi,
  type KetQua,
  type KetQuaRow,
} from "@/lib/types";

type MauNhan = "up" | "muted" | "down";
const MAU_NHAN_CLASS: Record<MauNhan, string> = {
  up: "bg-up-bg text-up",
  muted: "bg-card-elevated text-muted",
  down: "bg-down-bg text-down",
};

function NhanDienGiai({ nhan, mau }: { nhan: string; mau: MauNhan }) {
  return (
    <span
      className={
        "ml-1.5 inline-block rounded-full px-1.5 py-0.5 text-[10px] font-medium " +
        MAU_NHAN_CLASS[mau]
      }
    >
      {nhan}
    </span>
  );
}

function phanTram(v: number, chuSo = 1): string {
  return `${(v * 100).toFixed(chuSo)}%`;
}

function TieuDeCot({ nhan, giaiThich }: { nhan: string; giaiThich: string }) {
  return (
    <span className="flex items-center gap-1">
      {nhan}
      <Tooltip label={giaiThich}>
        <Info size={12} className="shrink-0 cursor-help text-muted" />
      </Tooltip>
    </span>
  );
}

function TomTatDeHieu({
  a1,
  b0,
  nhanA1,
}: {
  a1: KetQuaRow;
  b0?: KetQuaRow;
  nhanA1: string;
}) {
  const { t } = useNgonNgu();
  const loiSuatA1 = a1.loi_suat_nam_hoa_rong;
  const chenhLech = b0 ? loiSuatA1 - b0.loi_suat_nam_hoa_rong : null;

  return (
    <div className="flex flex-col gap-4 rounded-xl border border-border bg-card p-5">
      <div className="flex items-center gap-2">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent-soft text-accent">
          <TrendingUp size={16} />
        </span>
        <h3 className="text-sm font-semibold text-fg">
          {t.performancePage.summaryHeading}
        </h3>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-lg bg-card-elevated p-3">
          <p className="text-xs text-muted">
            <TieuDeCot
              nhan={t.performancePage.kpiReturn}
              giaiThich={t.performancePage.colReturnTip}
            />
          </p>
          <p
            className={
              "mt-1 text-xl font-semibold tabular-nums " +
              (loiSuatA1 >= 0 ? "text-up" : "text-down")
            }
          >
            {phanTram(loiSuatA1)}
          </p>
        </div>
        <div className="rounded-lg bg-card-elevated p-3">
          <p className="text-xs text-muted">
            <TieuDeCot
              nhan={t.performancePage.kpiWinRate}
              giaiThich={t.performancePage.colPrecisionTip}
            />
          </p>
          <p className="mt-1 text-xl font-semibold tabular-nums text-fg">
            {phanTram(a1.precision_at_k, 0)}
          </p>
        </div>
        <div className="rounded-lg bg-card-elevated p-3">
          <p className="text-xs text-muted">
            <TieuDeCot
              nhan={t.performancePage.kpiMaxDrawdown}
              giaiThich={t.performancePage.colMddTip}
            />
          </p>
          <p className="mt-1 text-xl font-semibold tabular-nums text-down">
            {phanTram(Math.abs(a1.mdd))}
          </p>
        </div>
      </div>

      <ul className="flex flex-col gap-2 text-sm text-fg">
        <li className="flex gap-2">
          <TrendingUp size={16} className="mt-0.5 shrink-0 text-muted" />
          <span>{t.performancePage.bullet1(nhanA1, phanTram(loiSuatA1))}</span>
        </li>
        {b0 && chenhLech !== null && (
          <li className="flex gap-2">
            <Scale size={16} className="mt-0.5 shrink-0 text-muted" />
            <span>
              {chenhLech >= 0
                ? t.performancePage.bullet2Higher(
                    phanTram(b0.loi_suat_nam_hoa_rong),
                    phanTram(Math.abs(chenhLech)),
                  )
                : t.performancePage.bullet2Lower(
                    phanTram(b0.loi_suat_nam_hoa_rong),
                    phanTram(Math.abs(chenhLech)),
                  )}
            </span>
          </li>
        )}
        <li className="flex gap-2">
          <Info size={16} className="mt-0.5 shrink-0 text-muted" />
          <span>
            {t.performancePage.bullet3(phanTram(a1.precision_at_k, 0))}
          </span>
        </li>
        <li className="flex gap-2">
          <ShieldAlert size={16} className="mt-0.5 shrink-0 text-muted" />
          <span>{t.performancePage.bullet4(phanTram(Math.abs(a1.mdd)))}</span>
        </li>
      </ul>

      <p className="flex items-start gap-1.5 text-xs text-muted">
        <AlertTriangle size={13} className="mt-0.5 shrink-0" />
        {t.performancePage.summaryDisclaimer}
      </p>
    </div>
  );
}

function PhuongPhapTinh() {
  const { t } = useNgonNgu();
  const [moRong, setMoRong] = useState(false);
  return (
    <div className="rounded-xl border border-border bg-card">
      <button
        type="button"
        onClick={() => setMoRong((v) => !v)}
        className="flex w-full items-center justify-between gap-2 p-5 text-left"
      >
        <div className="flex items-center gap-2">
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent-soft text-accent">
            <ListChecks size={16} />
          </span>
          <div>
            <h3 className="text-sm font-semibold text-fg">
              {t.performancePage.methodologyHeading}
            </h3>
            <p className="text-xs text-muted">
              {t.performancePage.methodologySub}
            </p>
          </div>
        </div>
        <ChevronDown
          size={18}
          className={
            "shrink-0 text-muted transition-transform " +
            (moRong ? "rotate-180" : "")
          }
        />
      </button>
      {moRong && (
        <div className="flex flex-col gap-4 border-t border-border p-5 pt-4">
          {t.performancePage.methodologySteps.map((buoc) => (
            <div key={buoc.tieuDe} className="flex gap-2.5">
              <CalendarClock size={16} className="mt-0.5 shrink-0 text-muted" />
              <div>
                <p className="text-sm font-medium text-fg">{buoc.tieuDe}</p>
                <p className="mt-0.5 text-sm text-muted">{buoc.noiDung}</p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function ResultsPanel() {
  const { t } = useNgonNgu();
  const NHAN_CAU_HINH: Record<string, string> = {
    A1: t.performancePage.strategyA1,
    B0: t.performancePage.strategyB0,
    B2: t.performancePage.strategyB2,
  };
  const NHAN_KHUNG_THOI_GIAN: Record<(typeof H_HOP_LE)[number], string> = {
    5: t.filterBar.days(5),
    10: t.filterBar.days(10),
    21: t.filterBar.days(21),
  };
  // Chỉ đổi NHÃN hiển thị cho người dùng - giá trị thật gửi lên API (`muc_chi_phi`) vẫn giữ nguyên
  // "thấp"/"cơ sở"/"cao" đúng hợp đồng backend (system_architecture.md mục 8.4), không đổi.
  const NHAN_MUC_CHI_PHI: Record<(typeof MUC_CHI_PHI_HOP_LE)[number], string> =
    {
      thấp: t.performancePage.costLow,
      "cơ sở": t.performancePage.costBase,
      cao: t.performancePage.costHigh,
    };

  function dienGiaiIC(v: number): { nhan: string; mau: MauNhan } {
    if (v >= 0.05) return { nhan: t.performancePage.badgeICStrong, mau: "up" };
    if (v >= 0.02)
      return { nhan: t.performancePage.badgeICWeakPositive, mau: "muted" };
    return { nhan: t.performancePage.badgeICWeak, mau: "down" };
  }
  function dienGiaiPrecision(v: number): { nhan: string; mau: MauNhan } {
    if (v >= 0.55)
      return { nhan: t.performancePage.badgeAboveRandom, mau: "up" };
    if (v >= 0.45)
      return { nhan: t.performancePage.badgeNearRandom, mau: "muted" };
    return { nhan: t.performancePage.badgeBelowRandom, mau: "down" };
  }
  function dienGiaiSharpe(v: number): { nhan: string; mau: MauNhan } {
    if (v >= 1) return { nhan: t.performancePage.badgeGood, mau: "up" };
    if (v >= 0.5) return { nhan: t.performancePage.badgeFair, mau: "up" };
    if (v >= 0) return { nhan: t.performancePage.badgeAverage, mau: "muted" };
    return { nhan: t.performancePage.badgePoor, mau: "down" };
  }

  const [h, setH] = useState<(typeof H_HOP_LE)[number]>(5);
  const [K, setK] = useState<(typeof K_HOP_LE)[number]>(10);
  const [muc_chi_phi, setMucChiPhi] =
    useState<(typeof MUC_CHI_PHI_HOP_LE)[number]>("cơ sở");
  const [ketQua, setKetQua] = useState<KetQua | null>(null);
  const [loi, setLoi] = useState<string | null>(null);

  useEffect(() => {
    layKetQua(h, K, muc_chi_phi).then((r) => {
      if (isLoi(r)) {
        setLoi(r.loi);
        setKetQua(null);
      } else {
        setLoi(null);
        setKetQua(r);
      }
    });
  }, [h, K, muc_chi_phi]);

  const a1 = ketQua?.bang.find((r) => r.cau_hinh === "A1");
  const b0 = ketQua?.bang.find((r) => r.cau_hinh === "B0");

  return (
    <div className="flex flex-col gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-fg">
          {t.performancePage.title}
        </h1>
        <p className="text-sm text-muted">{t.performancePage.subtitle}</p>
      </div>
      <div className="flex flex-wrap gap-4 rounded-xl border border-border bg-card p-3">
        <PillSelect
          nhan={t.filterBar.timeframe}
          tuy_chon={H_HOP_LE}
          gia_tri={h}
          onChange={setH}
          hienThi={(v) => NHAN_KHUNG_THOI_GIAN[v]}
        />
        <PillSelect
          nhan={t.filterBar.topDisplay}
          tuy_chon={K_HOP_LE}
          gia_tri={K}
          onChange={setK}
        />
        <PillSelect
          nhan={t.performancePage.costLevel}
          tuy_chon={MUC_CHI_PHI_HOP_LE}
          gia_tri={muc_chi_phi}
          onChange={setMucChiPhi}
          hienThi={(v) => NHAN_MUC_CHI_PHI[v]}
        />
      </div>

      {loi && <p className="text-sm text-down">{loi}</p>}

      {!loi && !ketQua && (
        <LoadingState
          tieuDe={t.performancePage.loadingTitle}
          moTa={t.performancePage.loadingSub}
        />
      )}

      {ketQua && (
        // `relative` + lớp phủ mờ dần bên phải (chỉ hiện dưới `sm`, `pointer-events-none` để không
        // chặn thao tác cuộn) — bảng đã cuộn ngang được từ trước (table không co hết cột xuống
        // dưới `w-full` do nội dung không ngắt dòng), chỉ thiếu dấu hiệu cho biết CÒN cột ẩn bên
        // phải trên màn hình hẹp. Thêm dòng chữ gợi ý tường minh (đúng tinh thần ngôn ngữ phổ
        // thông của sản phẩm) thay vì chỉ dựa vào hiệu ứng mờ dần, vốn không phải ai cũng nhận ra.
        <div className="relative rounded-xl border border-border bg-card">
          <p className="px-4 pt-3 text-xs text-muted sm:hidden">
            {t.performancePage.scrollHint}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <caption className="caption-top px-4 py-3 text-left text-xs text-muted">
                {t.performancePage.periodCaption(ketQua.tu_ngay, ketQua.den_ngay)}
              </caption>
              <thead className="bg-card-elevated text-left text-xs uppercase tracking-wide text-muted">
                <tr>
                  <th className="px-4 py-2.5">{t.performancePage.colStrategy}</th>
                  <th className="px-4 py-2.5">
                    <TieuDeCot
                      nhan={t.performancePage.colIC}
                      giaiThich={t.performancePage.colICTip}
                    />
                  </th>
                  <th className="px-4 py-2.5">
                    <TieuDeCot
                      nhan={t.performancePage.colPrecision}
                      giaiThich={t.performancePage.colPrecisionTip}
                    />
                  </th>
                  <th className="px-4 py-2.5">
                    <TieuDeCot
                      nhan={t.performancePage.colReturn}
                      giaiThich={t.performancePage.colReturnTip}
                    />
                  </th>
                  <th className="px-4 py-2.5">
                    <TieuDeCot
                      nhan={t.performancePage.colSharpe}
                      giaiThich={t.performancePage.colSharpeTip}
                    />
                  </th>
                  <th className="px-4 py-2.5">
                    <TieuDeCot
                      nhan={t.performancePage.colMdd}
                      giaiThich={t.performancePage.colMddTip}
                    />
                  </th>
                  <th className="px-4 py-2.5">
                    <TieuDeCot
                      nhan={t.performancePage.colTurnover}
                      giaiThich={t.performancePage.colTurnoverTip}
                    />
                  </th>
                </tr>
              </thead>
              <tbody>
                {ketQua.bang.map((r) => (
                  <tr
                    key={r.cau_hinh}
                    className="border-t border-border hover:bg-card-elevated"
                  >
                    <td className="px-4 py-2.5 font-medium">
                      {NHAN_CAU_HINH[r.cau_hinh] ?? r.cau_hinh}
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.rank_ic.toFixed(4)}
                      <NhanDienGiai {...dienGiaiIC(r.rank_ic)} />
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.precision_at_k.toFixed(4)}
                      <NhanDienGiai {...dienGiaiPrecision(r.precision_at_k)} />
                    </td>
                    <td
                      className={
                        "px-4 py-2.5 tabular-nums " +
                        (r.loi_suat_nam_hoa_rong >= 0 ? "text-up" : "text-down")
                      }
                    >
                      {r.loi_suat_nam_hoa_rong.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.sharpe_rong.toFixed(4)}
                      <NhanDienGiai {...dienGiaiSharpe(r.sharpe_rong)} />
                    </td>
                    <td className="px-4 py-2.5 tabular-nums text-down">
                      {r.mdd.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.turnover.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div
            className="pointer-events-none absolute inset-y-0 right-0 w-8 rounded-r-xl bg-gradient-to-l from-card to-transparent sm:hidden"
            aria-hidden
          />
        </div>
      )}

      {ketQua && a1 && (
        <TomTatDeHieu a1={a1} b0={b0} nhanA1={NHAN_CAU_HINH.A1} />
      )}

      {ketQua && <PhuongPhapTinh />}
    </div>
  );
}
