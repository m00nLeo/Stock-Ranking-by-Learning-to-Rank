"use client";

// Logo công ty cạnh mã cổ phiếu — 696/707 mã có logo thật (lấy từ thư mục `/LOGO/` công khai của
// CDN cafefnew.mediacdn.vn, qua `lib/logoMap.ts`); 11 mã còn lại (và BẤT KỲ URL nào lỗi lúc tải,
// vd CafeF đổi tên file) tự rơi về một huy hiệu chữ cái — màu tự sinh nhất quán theo mã (giống
// cách Slack/Notion hiện ảnh đại diện khi chưa có ảnh thật) — không bao giờ để trống/vỡ giao diện.
import { useState } from "react";

import { LOGO_THEO_MA } from "@/lib/logoMap";

const CDN_LOGO = "https://cafefnew.mediacdn.vn/LOGO/";

const BANG_MAU_HUY_HIEU = [
  "#6D5DFC",
  "#F59E0B",
  "#10B981",
  "#EF4444",
  "#3B82F6",
  "#8B5CF6",
  "#EC4899",
  "#14B8A6",
  "#F97316",
  "#84CC16",
];

function mauTheoMa(ma: string): string {
  let h = 0;
  for (let i = 0; i < ma.length; i++) h = (h * 31 + ma.charCodeAt(i)) >>> 0;
  return BANG_MAU_HUY_HIEU[h % BANG_MAU_HUY_HIEU.length];
}

function HuyHieuChuCai({ ma, size }: { ma: string; size: number }) {
  return (
    <span
      className="inline-flex shrink-0 items-center justify-center rounded-full font-semibold text-white"
      style={{ width: size, height: size, backgroundColor: mauTheoMa(ma), fontSize: Math.max(8, size * 0.38) }}
    >
      {ma.slice(0, 2).toUpperCase()}
    </span>
  );
}

export function TickerLogo({ ma, size = 22 }: { ma: string; size?: number }) {
  const [loiAnh, setLoiAnh] = useState(false);
  const tenFile = LOGO_THEO_MA[ma];

  if (!tenFile || loiAnh) return <HuyHieuChuCai ma={ma} size={size} />;

  // Khung tròn, cùng kích thước cho MỌI mã — nhưng dùng `object-contain` (không cắt ảnh) để không
  // che mất phần chữ/icon của logo gốc như `object-cover` trước đây, giống cách TradingView hiện
  // logo (luôn thấy trọn vẹn ảnh, có khoảng đệm quanh logo nếu ảnh không vừa khít khung tròn).
  return (
    <span
      className="inline-flex shrink-0 items-center justify-center overflow-hidden rounded-full border border-border bg-white p-0.5"
      style={{ width: size, height: size }}
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- ảnh ngoài (CafeF CDN), không biết
          trước kích thước gốc của từng mã; đã xử lý lỗi tải qua onError để rơi về huy hiệu chữ cái. */}
      <img
        src={CDN_LOGO + tenFile}
        alt=""
        style={{ maxWidth: "100%", maxHeight: "100%" }}
        className="object-contain"
        onError={() => setLoiAnh(true)}
      />
    </span>
  );
}
