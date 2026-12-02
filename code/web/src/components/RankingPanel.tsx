"use client";

import { Info } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import {
  FilterBar,
  NGANH_TUY_CHON,
  SAN_TUY_CHON,
} from "@/components/filters/FilterBar";
import { TrendBadge } from "@/components/dashboard/TrendBadge";
import { useNgonNgu } from "@/components/shell/LanguageContext";
import { LoadingState } from "@/components/shell/LoadingState";
import { Tooltip } from "@/components/shell/Tooltip";
import { TickerLogo } from "@/components/TickerLogo";
import {
  layDanhSachMa,
  layDanhSachMaCongTy,
  layNgayHopLe,
  layXepHang,
} from "@/lib/api";
import { dichTenCongTy, NHAN_NGANH } from "@/lib/i18n/translations";
import { H_HOP_LE, K_HOP_LE, isLoi, type XepHang } from "@/lib/types";

export function RankingPanel() {
  const { ngonNgu, t } = useNgonNgu();
  const [h, setH] = useState<(typeof H_HOP_LE)[number]>(5);
  const [K, setK] = useState<(typeof K_HOP_LE)[number]>(10);
  const [san, setSan] = useState<(typeof SAN_TUY_CHON)[number]>("Tất cả");
  const [nganh, setNganh] = useState<(typeof NGANH_TUY_CHON)[number]>("Tất cả");
  const [congTy, setCongTy] = useState<string | null>(null);
  const [ngayHopLe, setNgayHopLe] = useState<string[]>([]);
  const [ngay, setNgay] = useState<string | null>(null);
  const [daTaiTheoNganh, setDaTaiTheoNganh] = useState<{
    nganh: string;
    ma: Set<string>;
  } | null>(null);
  const [tenCongTyTheoMa, setTenCongTyTheoMa] = useState<
    Record<string, string>
  >({});
  const [nganhTheoMa, setNganhTheoMa] = useState<Record<string, string>>({});
  const [ketQua, setKetQua] = useState<XepHang | null>(null);
  const [loi, setLoi] = useState<string | null>(null);

  useEffect(() => {
    layNgayHopLe(h).then((r) => {
      if (isLoi(r)) {
        setLoi(r.loi);
        return;
      }
      setNgayHopLe(r.ngay);
      setNgay((hien_tai) =>
        hien_tai && r.ngay.includes(hien_tai)
          ? hien_tai
          : (r.ngay[r.ngay.length - 1] ?? null),
      );
    });
  }, [h]);

  useEffect(() => {
    if (nganh === "Tất cả") return;
    let huy = false;
    layDanhSachMa(null, nganh).then((r) => {
      if (!huy && !isLoi(r)) setDaTaiTheoNganh({ nganh, ma: new Set(r.ma) });
    });
    return () => {
      huy = true;
    };
  }, [nganh]);

  useEffect(() => {
    layDanhSachMaCongTy().then((r) => {
      if (!isLoi(r)) {
        const congTyMap: Record<string, string> = {};
        const nganhMap: Record<string, string> = {};
        for (const d of r.danh_sach) {
          congTyMap[d.ma] = d.cong_ty;
          if (d.nganh) nganhMap[d.ma] = d.nganh;
        }
        setTenCongTyTheoMa(congTyMap);
        setNganhTheoMa(nganhMap);
      }
    });
  }, []);

  const maTheoNganh =
    nganh !== "Tất cả" && daTaiTheoNganh?.nganh === nganh
      ? daTaiTheoNganh.ma
      : null;

  useEffect(() => {
    if (!ngay) return;
    layXepHang(ngay, h, K).then((r) => {
      if (isLoi(r)) {
        setLoi(r.loi);
        setKetQua(null);
      } else {
        setLoi(null);
        setKetQua(r);
      }
    });
  }, [ngay, h, K]);

  const danh_sach_loc = useMemo(() => {
    if (!ketQua) return [];
    return ketQua.danh_sach.filter((r) => {
      if (san !== "Tất cả" && r.san !== san) return false;
      if (maTheoNganh && !maTheoNganh.has(r.ma)) return false;
      if (congTy && r.ma !== congTy) return false;
      return true;
    });
  }, [ketQua, san, maTheoNganh, congTy]);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-2">
        <h2 className="text-lg font-semibold text-fg">
          {t.rankingPanel.heading}
        </h2>
        <Tooltip label={t.rankingPanel.headingTooltip}>
          <Info size={15} className="text-muted" />
        </Tooltip>
      </div>

      <FilterBar
        h={h}
        onHChange={setH}
        K={K}
        onKChange={setK}
        san={san}
        onSanChange={setSan}
        nganh={nganh}
        onNganhChange={setNganh}
        congTy={congTy}
        onCongTyChange={setCongTy}
        ngayHopLe={ngayHopLe}
        ngay={ngay}
        onNgayChange={setNgay}
      />

      {loi && <p className="text-sm text-down">{loi}</p>}

      {!loi && !ketQua && (
        <LoadingState
          tieuDe={t.rankingPanel.loadingTitle}
          moTa={t.rankingPanel.loadingSub}
        />
      )}

      {ketQua && (
        <div className="overflow-x-auto rounded-xl border border-border bg-card">
          <table className="w-full text-sm">
            <caption className="caption-top px-4 py-3 text-left text-xs text-muted">
              {t.rankingPanel.dataAsOf(ketQua.ngay_du_lieu)}
            </caption>
            <thead className="bg-card-elevated text-left text-xs uppercase tracking-wide text-muted">
              <tr>
                <th className="px-4 py-2.5">{t.rankingPanel.colRank}</th>
                <th className="px-4 py-2.5">{t.rankingPanel.colTicker}</th>
                <th className="px-4 py-2.5">{t.rankingPanel.colCompany}</th>
                <th className="px-4 py-2.5">{t.rankingPanel.colSector}</th>
                <th className="px-4 py-2.5">{t.rankingPanel.colExchange}</th>
                <th className="px-4 py-2.5">{t.rankingPanel.colScore}</th>
                <th className="px-4 py-2.5">{t.rankingPanel.colTrend}</th>
              </tr>
            </thead>
            <tbody>
              {danh_sach_loc.map((r) => (
                <tr
                  key={r.ma}
                  className="border-t border-border hover:bg-card-elevated"
                >
                  <td className="px-4 py-2.5 tabular-nums">{r.hang}</td>
                  <td className="px-4 py-2.5 font-medium">
                    <span className="flex items-center gap-2">
                      <TickerLogo ma={r.ma} size={20} />
                      {r.ma}
                    </span>
                  </td>
                  <td className="max-w-[16rem] truncate px-4 py-2.5 text-muted">
                    {tenCongTyTheoMa[r.ma]
                      ? dichTenCongTy(tenCongTyTheoMa[r.ma], ngonNgu)
                      : t.common.none}
                  </td>
                  <td className="max-w-48 truncate px-4 py-2.5 text-muted">
                    {nganhTheoMa[r.ma]
                      ? (NHAN_NGANH[ngonNgu][nganhTheoMa[r.ma]] ??
                        nganhTheoMa[r.ma])
                      : t.common.none}
                  </td>
                  <td className="px-4 py-2.5 text-muted">{r.san}</td>
                  <td className="px-4 py-2.5 tabular-nums">
                    {r.diem_xep_hang.toFixed(4)}
                  </td>
                  <td className="px-4 py-2.5">
                    <TrendBadge diem={r.diem_xu_huong} />
                  </td>
                </tr>
              ))}
              {danh_sach_loc.length === 0 && (
                <tr>
                  <td colSpan={7} className="px-4 py-6 text-center text-muted">
                    {t.rankingPanel.noMatch}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
