"use client";

// Ô tìm công ty/mã — gõ để lọc phía client (≤707 dòng, không cần debounce/server-side search).
// Chuẩn hoá bỏ dấu khi so khớp để người dùng không cần gõ đúng dấu tiếng Việt.
import * as Popover from "@radix-ui/react-popover";
import { Check, ChevronDown, Info, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { layDanhSachMaCongTy } from "@/lib/api";
import { dichTenCongTy } from "@/lib/i18n/translations";
import { isLoi, type MaCongTy } from "@/lib/types";
import { useNgonNgu } from "@/components/shell/LanguageContext";
import { Tooltip } from "@/components/shell/Tooltip";
import { TickerLogo } from "@/components/TickerLogo";

function boDau(s: string): string {
  return s
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "D")
    .toLowerCase();
}

type Props = {
  san?: string | null;
  nganh?: string | null;
  gia_tri: string | null;
  onChange: (ma: string | null) => void;
  nhan?: string;
  // true: không cho chọn "Tất cả" — dùng ở nơi luôn cần đúng một mã cụ thể (vd. trang Xu hướng).
  batBuocChon?: boolean;
  // Khi khác null: chỉ hiện các mã nằm trong tập này — lọc thêm HOÀN TOÀN PHÍA CLIENT, áp dụng sau
  // bộ lọc san/nganh phía server (vd. trang Xu hướng lọc tiếp theo đúng ngày quyết định đang xem).
  macHopLe?: ReadonlySet<string> | null;
  // Chú thích nhỏ (icon "i", hiện tooltip khi hover) cạnh nhãn — dùng để giải thích vì sao danh sách
  // đã bị thu hẹp (vd. "đã lọc theo ngày đang xem").
  ghiChu?: string;
};

export function CompanyCombobox({
  san = null,
  nganh = null,
  gia_tri,
  onChange,
  nhan,
  batBuocChon = false,
  macHopLe = null,
  ghiChu,
}: Props) {
  const { ngonNgu, t } = useNgonNgu();
  const nhanThat = nhan ?? t.filterBar.company;
  const [danhSach, setDanhSach] = useState<MaCongTy[]>([]);
  const [open, setOpen] = useState(false);
  const [tuKhoa, setTuKhoa] = useState("");

  useEffect(() => {
    layDanhSachMaCongTy(san, nganh).then((r) => {
      if (!isLoi(r)) setDanhSach(r.danh_sach);
    });
  }, [san, nganh]);

  const danhSachHopLe = useMemo(
    () => (macHopLe ? danhSach.filter((d) => macHopLe.has(d.ma)) : danhSach),
    [danhSach, macHopLe]
  );

  const loc = useMemo(() => {
    // Hiện ĐẦY ĐỦ danh sách (≤707 mã) để cuộn chọn — không cắt bớt, vì danh sách này chỉ lọc thêm
    // (thu hẹp) theo từ khoá gõ vào, không phải nguồn dữ liệu cần phân trang.
    if (!tuKhoa.trim()) return danhSachHopLe;
    const q = boDau(tuKhoa);
    return danhSachHopLe.filter((d) => boDau(d.ma).includes(q) || boDau(d.cong_ty).includes(q));
  }, [danhSachHopLe, tuKhoa]);

  const daChon = danhSach.find((d) => d.ma === gia_tri);
  const vanBanTrongRong = batBuocChon ? t.filterBar.chooseTicker : t.filterBar.allOf(nhanThat);

  return (
    <div className="flex min-w-0 flex-col gap-1 text-xs font-medium text-muted">
      <span className="flex items-center gap-1">
        {nhanThat}
        {ghiChu && (
          <Tooltip label={ghiChu}>
            <Info size={12} className="shrink-0 cursor-help text-muted" />
          </Tooltip>
        )}
      </span>
      <Popover.Root open={open} onOpenChange={setOpen}>
        <Popover.Trigger asChild>
          <button
            type="button"
            className="flex h-9 w-full items-center justify-between gap-2 rounded-lg border border-border bg-card px-3 text-left text-sm text-fg hover:border-accent"
          >
            <span className="flex min-w-0 items-center gap-2">
              {daChon && <TickerLogo ma={daChon.ma} size={18} />}
              <span className="truncate">{daChon ? `${daChon.ma} · ${dichTenCongTy(daChon.cong_ty, ngonNgu)}` : vanBanTrongRong}</span>
            </span>
            <ChevronDown size={14} className="shrink-0 text-muted" />
          </button>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            align="start"
            sideOffset={8}
            className="z-50 w-72 rounded-xl border border-border bg-card shadow-lg"
          >
            <div className="flex items-center gap-2 border-b border-border px-3 py-2">
              <Search size={14} className="text-muted" />
              <input
                autoFocus
                value={tuKhoa}
                onChange={(e) => setTuKhoa(e.target.value)}
                placeholder={t.filterBar.searchPlaceholder}
                className="w-full bg-transparent text-sm text-fg outline-none"
              />
            </div>
            <div className="max-h-72 overflow-y-auto p-1">
              {!batBuocChon && (
                <button
                  type="button"
                  onClick={() => {
                    onChange(null);
                    setOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-sm text-fg hover:bg-card-elevated"
                >
                  {vanBanTrongRong}
                  {!gia_tri && <Check size={14} className="text-accent" />}
                </button>
              )}
              {loc.map((d) => (
                <button
                  key={d.ma}
                  type="button"
                  onClick={() => {
                    onChange(d.ma);
                    setOpen(false);
                  }}
                  className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-sm text-fg hover:bg-card-elevated"
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <TickerLogo ma={d.ma} size={20} />
                    <span className="truncate">
                      <span className="font-medium">{d.ma}</span>{" "}
                      <span className="text-muted">· {dichTenCongTy(d.cong_ty, ngonNgu)}</span>
                    </span>
                  </span>
                  {gia_tri === d.ma && (
                    <Check size={14} className="shrink-0 text-accent" />
                  )}
                </button>
              ))}
              {loc.length === 0 && <p className="px-2.5 py-3 text-center text-sm text-muted">{t.common.notFound}</p>}
            </div>
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    </div>
  );
}
