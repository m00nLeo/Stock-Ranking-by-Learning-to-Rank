"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";

const STORAGE_KEY = "rankfolio:sidebar-collapsed";

type Ctx = {
  collapsed: boolean;
  toggle: () => void;
  mobileOpen: boolean;
  openMobile: () => void;
  closeMobile: () => void;
};
const SidebarCtx = createContext<Ctx | null>(null);

export function SidebarProvider({ children }: { children: ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const pathname = usePathname();

  useEffect(() => {
    // Đọc tuỳ chọn đã lưu CHỈ sau khi mount (localStorage không có trên server, không suy được từ
    // props/lượt render trước) — cùng cách ThemeToggle xử lý cờ "đã gắn vào DOM phía client".
    try {
      // eslint-disable-next-line react-hooks/set-state-in-effect
      if (window.localStorage.getItem(STORAGE_KEY) === "1") setCollapsed(true);
    } catch {
      // localStorage có thể không khả dụng (chế độ riêng tư) — bỏ qua, dùng mặc định mở rộng.
    }
  }, []);

  // Đóng drawer di động mỗi khi điều hướng sang trang khác — người dùng bấm một mục trong menu là
  // coi như đã xong việc với menu, không cần tự bấm đóng lần nữa (cùng hành vi mọi app di động).
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- đổi theo pathname, không suy được từ lượt render trước.
    setMobileOpen(false);
  }, [pathname]);

  function toggle() {
    setCollapsed((truoc) => {
      const sau = !truoc;
      try {
        window.localStorage.setItem(STORAGE_KEY, sau ? "1" : "0");
      } catch {
        // bỏ qua
      }
      return sau;
    });
  }

  return (
    <SidebarCtx.Provider
      value={{
        collapsed,
        toggle,
        mobileOpen,
        openMobile: () => setMobileOpen(true),
        closeMobile: () => setMobileOpen(false),
      }}
    >
      {children}
    </SidebarCtx.Provider>
  );
}

export function useSidebar() {
  const ctx = useContext(SidebarCtx);
  if (!ctx) throw new Error("useSidebar phải được gọi bên trong SidebarProvider");
  return ctx;
}
