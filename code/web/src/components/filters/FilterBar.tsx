"use client";

import { H_HOP_LE, K_HOP_LE, NGANH_HOP_LE } from "@/lib/types";
import { NHAN_NGANH } from "@/lib/i18n/translations";
import { PopoverCalendarTrigger } from "@/components/calendar/PopoverCalendarTrigger";
import { useNgonNgu } from "@/components/shell/LanguageContext";

import { CompactSelect } from "./CompactSelect";
import { CompanyCombobox } from "./CompanyCombobox";

const SAN_TUY_CHON = ["Tất cả", "HOSE", "HNX"] as const;
const NGANH_TUY_CHON = ["Tất cả", ...NGANH_HOP_LE] as const;

export type FilterBarProps = {
  h: (typeof H_HOP_LE)[number];
  onHChange: (v: (typeof H_HOP_LE)[number]) => void;
  K: (typeof K_HOP_LE)[number];
  onKChange: (v: (typeof K_HOP_LE)[number]) => void;
  san: (typeof SAN_TUY_CHON)[number];
  onSanChange: (v: (typeof SAN_TUY_CHON)[number]) => void;
  nganh: (typeof NGANH_TUY_CHON)[number];
  onNganhChange: (v: (typeof NGANH_TUY_CHON)[number]) => void;
  congTy: string | null;
  onCongTyChange: (v: string | null) => void;
  ngayHopLe: string[];
  ngay: string | null;
  onNgayChange: (iso: string) => void;
};

export function FilterBar(p: FilterBarProps) {
  const { ngonNgu, t } = useNgonNgu();
  const nhanNganh = (v: (typeof NGANH_TUY_CHON)[number]) => (v === "Tất cả" ? t.common.all : NHAN_NGANH[ngonNgu][v] ?? v);
  const nhanKhungThoiGian: Record<(typeof H_HOP_LE)[number], string> = {
    5: t.filterBar.days(5),
    10: t.filterBar.days(10),
    21: t.filterBar.days(21),
  };

  return (
    <div className="grid grid-cols-2 gap-3 rounded-xl border border-border bg-card p-3 sm:grid-cols-3 lg:grid-cols-6">
      <PopoverCalendarTrigger
        ngayHopLe={p.ngayHopLe}
        gia_tri={p.ngay}
        onChange={p.onNgayChange}
        nhan={t.filterBar.date}
        trongRong={t.filterBar.chooseDate}
      />
      <CompactSelect
        nhan={t.filterBar.exchange}
        tuy_chon={SAN_TUY_CHON}
        gia_tri={p.san}
        onChange={p.onSanChange}
        hienThi={(v) => (v === "Tất cả" ? t.common.all : v)}
      />
      <CompactSelect nhan={t.filterBar.sector} tuy_chon={NGANH_TUY_CHON} gia_tri={p.nganh} onChange={p.onNganhChange} hienThi={nhanNganh} />
      <CompanyCombobox
        san={p.san === "Tất cả" ? null : p.san}
        nganh={p.nganh === "Tất cả" ? null : p.nganh}
        gia_tri={p.congTy}
        onChange={p.onCongTyChange}
        nhan={t.filterBar.company}
      />
      <CompactSelect
        nhan={t.filterBar.timeframe}
        tuy_chon={H_HOP_LE}
        gia_tri={p.h}
        onChange={p.onHChange}
        hienThi={(v) => nhanKhungThoiGian[v]}
      />
      <CompactSelect nhan={t.filterBar.topDisplay} tuy_chon={K_HOP_LE} gia_tri={p.K} onChange={p.onKChange} />
    </div>
  );
}

export { NGANH_TUY_CHON, SAN_TUY_CHON };
