"use client";

// Lịch chọn ngày, khoá hẳn (không bấm được) mọi ngày KHÔNG thuộc danh sách ngày quyết định hợp lệ
// của khung h đang chọn — dùng `react-day-picker` (đã khảo sát riêng cho hệ sinh thái React, không
// suy luận từ kết quả khảo sát Gradio/Python trước đó): `disabled` nhận một hàm vị từ
// `(date: Date) => boolean`, đủ để khoá theo đúng một tập ngày cụ thể (không chỉ theo khoảng/thứ
// trong tuần) — xem `node_modules/react-day-picker/dist/esm/types/props.d.ts` (Matcher).
import "react-day-picker/style.css";

import { format, isSameMonth, parseISO } from "date-fns";
import { useMemo, useState } from "react";
import { DayPicker } from "react-day-picker";

import { useNgonNgu } from "@/components/shell/LanguageContext";

type Props = {
  ngayHopLe: string[]; // "YYYY-MM-DD", từ GET /ngay_hop_le
  gia_tri: string | null;
  onChange: (iso: string) => void;
};

export function DateCalendar({ ngayHopLe, gia_tri, onChange }: Props) {
  const { t } = useNgonNgu();
  const tapHopLe = useMemo(() => new Set(ngayHopLe), [ngayHopLe]);
  const selected = gia_tri ? parseISO(gia_tri) : undefined;
  const [thang_hien, setThangHien] = useState<Date>(selected ?? new Date());
  // Theo dõi `gia_tri` của LƯỢT RENDER TRƯỚC (kỹ thuật "điều chỉnh state lúc render" của React,
  // thay cho useEffect) — `gia_tri` thường đến BẤT ĐỒNG BỘ (chờ /ngay_hop_le xong) sau lần vẽ đầu;
  // khi nó đổi (lần đầu nạp, hoặc đổi h kéo theo đổi ngày mặc định) và tháng đang xem không còn
  // chứa ngày đó, nhảy lịch sang đúng tháng đó NGAY TRONG LƯỢT RENDER NÀY. Không đụng `thang_hien`
  // khi người dùng tự bấm nút lùi/tới xem tháng khác (gia_tri không đổi lúc đó).
  const [gia_tri_truoc, setGiaTriTruoc] = useState(gia_tri);
  if (gia_tri !== gia_tri_truoc) {
    setGiaTriTruoc(gia_tri);
    if (selected && !isSameMonth(selected, thang_hien)) setThangHien(selected);
  }

  return (
    <div
      className="inline-block rounded-xl border border-border bg-card p-2"
      style={{ ["--rdp-accent-color" as string]: "var(--accent)", ["--rdp-accent-background-color" as string]: "var(--accent-soft)" }}
    >
      <DayPicker
        mode="single"
        selected={selected}
        month={thang_hien}
        onMonthChange={setThangHien}
        onSelect={(ngay) => {
          if (ngay) onChange(format(ngay, "yyyy-MM-dd"));
        }}
        disabled={(ngay) => !tapHopLe.has(format(ngay, "yyyy-MM-dd"))}
      />
      <p className="px-2 pb-1 text-xs text-muted">{gia_tri ? t.dateCalendar.selected(gia_tri) : t.dateCalendar.notSelected}</p>
    </div>
  );
}
