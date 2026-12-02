"use client";

// Rút từ FinalDashboard.tsx cũ: xếp hạng cố định tại ngày quyết định CUỐI CÙNG của giai đoạn test
// cho một khung h/K — KHÔNG đổi theo ngày người dùng chọn ở bộ lọc trang Xếp hạng (hai luồng dữ
// liệu độc lập, không được gộp chung state).
import { useEffect, useState } from "react";

import { layNgayHopLe, layXepHang } from "@/lib/api";
import { isLoi, type XepHang } from "@/lib/types";

export function useFinalBenchmark(h: number, K: number) {
  const [ketQua, setKetQua] = useState<XepHang | null>(null);
  const [loi, setLoi] = useState<string | null>(null);

  useEffect(() => {
    let huy = false;
    layNgayHopLe(h).then((r) => {
      if (huy) return;
      if (isLoi(r) || r.ngay.length === 0) {
        setLoi(isLoi(r) ? r.loi : "chưa có ngày quyết định nào cho khung này");
        return;
      }
      const ngay_cuoi = r.ngay[r.ngay.length - 1];
      layXepHang(ngay_cuoi, h, K).then((r2) => {
        if (huy) return;
        if (isLoi(r2)) {
          setLoi(r2.loi);
          setKetQua(null);
        } else {
          setLoi(null);
          setKetQua(r2);
        }
      });
    });
    return () => {
      huy = true;
    };
  }, [h, K]);

  return { ketQua, loi };
}
