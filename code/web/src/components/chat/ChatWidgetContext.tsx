"use client";

// Trạng thái CHUNG của trợ lý — sống ở (dashboard)/layout.tsx nên KHÔNG mất khi chuyển trang (chỉ
// mất khi tải lại trang, đúng hành vi hiện có: không có bộ nhớ phía server). Bong bóng chat nổi VÀ
// trang /assistant đều đọc/ghi CÙNG một mảng lịch sử ở đây — gửi một câu hỏi ở nơi nào cũng hiện ra
// ở nơi kia ngay lập tức, vì cả hai chỉ là hai cách HIỂN THỊ của cùng một state.
import { createContext, useContext, useState, type ReactNode } from "react";

import { useNgonNgu } from "@/components/shell/LanguageContext";
import { guiChatbot } from "@/lib/api";

export type LuotHoiDap = {
  id: number;
  cau_hoi: string;
  tra_loi: string | null;
  roi_ve_bang_mau?: boolean;
  dang_cho?: boolean;
};

let demId = 0;

type Ctx = {
  isOpen: boolean;
  open: () => void;
  close: () => void;
  toggle: () => void;
  lichSu: LuotHoiDap[];
  dangGui: boolean;
  gui: (cauHoi: string) => Promise<void>;
};
const ChatWidgetCtx = createContext<Ctx | null>(null);

export function ChatWidgetProvider({ children }: { children: ReactNode }) {
  const { ngonNgu } = useNgonNgu();
  const [isOpen, setIsOpen] = useState(false);
  const [lichSu, setLichSu] = useState<LuotHoiDap[]>([]);
  const [dangGui, setDangGui] = useState(false);

  async function gui(cauHoiTho: string) {
    const noiDung = cauHoiTho.trim();
    if (!noiDung || dangGui) return;
    const id = ++demId;
    setLichSu((ls) => [...ls, { id, cau_hoi: noiDung, tra_loi: null, dang_cho: true }]);
    setDangGui(true);
    const ketQua = await guiChatbot(noiDung, ngonNgu);
    setLichSu((ls) =>
      ls.map((l) => (l.id === id ? { ...l, tra_loi: ketQua.tra_loi, roi_ve_bang_mau: ketQua.roi_ve_bang_mau, dang_cho: false } : l))
    );
    setDangGui(false);
  }

  const value: Ctx = {
    isOpen,
    open: () => setIsOpen(true),
    close: () => setIsOpen(false),
    toggle: () => setIsOpen((v) => !v),
    lichSu,
    dangGui,
    gui,
  };
  return <ChatWidgetCtx.Provider value={value}>{children}</ChatWidgetCtx.Provider>;
}

export function useChatWidget() {
  const ctx = useContext(ChatWidgetCtx);
  if (!ctx) throw new Error("useChatWidget phải được gọi bên trong ChatWidgetProvider");
  return ctx;
}
