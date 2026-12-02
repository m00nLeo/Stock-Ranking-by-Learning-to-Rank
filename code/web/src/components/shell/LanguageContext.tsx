"use client";

// Ngữ cảnh ngôn ngữ toàn ứng dụng (vi/en) — lưu localStorage, đọc lại sau khi gắn vào DOM (giống
// cách next-themes xử lý, tránh lệch nội dung HTML server/client lúc thuỷ hoá). `t` là object từ
// điển của ngôn ngữ đang chọn (xem lib/i18n/translations.ts) — component chỉ cần `t.xxx.yyy`,
// không tự tra `BAN_DICH[ngonNgu]` ở từng nơi dùng.
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

import { BAN_DICH, type NgonNgu, type TuDien } from "@/lib/i18n/translations";

const KHOA_LUU = "rankfolio-ngon-ngu";

type Ctx = {
  ngonNgu: NgonNgu;
  setNgonNgu: (v: NgonNgu) => void;
  t: TuDien;
};
const LanguageCtx = createContext<Ctx | null>(null);

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [ngonNgu, setNgonNguState] = useState<NgonNgu>("vi");

  useEffect(() => {
    try {
      const luu = localStorage.getItem(KHOA_LUU);
      // eslint-disable-next-line react-hooks/set-state-in-effect -- đọc một giá trị ngoài (localStorage), không suy được từ props/lượt render trước, chỉ chạy một lần lúc gắn vào DOM (giống cờ `mounted` của ThemeToggle).
      if (luu === "vi" || luu === "en") setNgonNguState(luu);
    } catch {
      // localStorage có thể chặn (chế độ riêng tư...) — bỏ qua, giữ mặc định "vi".
    }
  }, []);

  function setNgonNgu(v: NgonNgu) {
    setNgonNguState(v);
    try {
      localStorage.setItem(KHOA_LUU, v);
    } catch {
      // bỏ qua nếu không lưu được
    }
  }

  // Cập nhật thuộc tính lang của <html> cho đúng khả năng tiếp cận — thao tác DOM trực tiếp, không
  // phải setState, nên không vi phạm react-hooks/set-state-in-effect.
  useEffect(() => {
    document.documentElement.lang = ngonNgu;
  }, [ngonNgu]);

  const value: Ctx = { ngonNgu, setNgonNgu, t: BAN_DICH[ngonNgu] };
  return <LanguageCtx.Provider value={value}>{children}</LanguageCtx.Provider>;
}

export function useNgonNgu() {
  const ctx = useContext(LanguageCtx);
  if (!ctx) throw new Error("useNgonNgu phải được gọi bên trong LanguageProvider");
  return ctx;
}
