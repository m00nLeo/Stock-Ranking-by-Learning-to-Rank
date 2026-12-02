"use client";

import { useEffect } from "react";
import { ChevronLeft, ChevronRight, LineChart, MessagesSquare, TrendingUp, Trophy, X } from "lucide-react";

import { LanguageToggle } from "@/components/LanguageToggle";
import { ThemeToggle } from "@/components/ThemeToggle";

import { useNgonNgu } from "./LanguageContext";
import { Logo } from "./Logo";
import { useSidebar } from "./SidebarContext";
import { SidebarNavItem } from "./SidebarNavItem";
import { Tooltip } from "./Tooltip";

export function Sidebar() {
  const { collapsed, toggle, mobileOpen, closeMobile } = useSidebar();
  const { t } = useNgonNgu();

  // Phím Escape đóng drawer di động — cùng quy ước đóng bằng Escape đã dùng ở lịch popover
  // (DateCalendar.tsx), chỉ áp dụng khi drawer đang mở (tránh bắt phím toàn cục không cần thiết).
  useEffect(() => {
    if (!mobileOpen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") closeMobile();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileOpen, closeMobile]);

  return (
    <>
      {/* Lớp phủ nền tối, chỉ hiển thị dưới md khi drawer mở — bấm ra ngoài để đóng, giống cơ chế
          đã dùng ở popover lịch/combobox công ty. */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-[45] bg-black/50 md:hidden"
          onClick={closeMobile}
          aria-hidden
        />
      )}
      <aside
        className={
          "flex flex-col border-r border-border bg-sidebar-bg transition-[width,transform] duration-200 " +
          // Di động (<md): drawer cố định phủ toàn chiều cao, trượt vào/ra từ bên trái, luôn hiện
          // đầy đủ nhãn (bỏ qua trạng thái "thu gọn" vốn chỉ có ý nghĩa khi sidebar nằm cố định
          // trong luồng trang trên desktop). Desktop (md+): quay lại rail tĩnh trong luồng, rộng
          // theo `collapsed` như cũ.
          "fixed inset-y-0 left-0 z-50 w-72 " +
          (mobileOpen ? "translate-x-0" : "-translate-x-full") +
          " md:static md:z-auto md:translate-x-0 md:shrink-0 " +
          (collapsed ? "md:w-[72px]" : "md:w-60")
        }
      >
        <div className="flex items-center justify-between px-4 py-5">
          {/* Di động: luôn hiện đầy đủ tên (drawer rộng 72, không áp dụng khái niệm "thu gọn" của
              desktop). Desktop: theo đúng `collapsed` như cũ. Tách hai bản render vì prop
              `expanded` không tự đổi theo breakpoint bằng CSS thuần. */}
          <span className="md:hidden">
            <Logo expanded />
          </span>
          <span className="hidden md:block">
            <Logo expanded={!collapsed} />
          </span>
          <button
            type="button"
            onClick={closeMobile}
            aria-label={t.sidebar.closeMenuAria}
            className="rounded-lg p-1.5 text-muted hover:bg-card-elevated hover:text-fg md:hidden"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="flex flex-1 flex-col gap-1 px-2.5">
          <SidebarNavItem icon={Trophy} label={t.sidebar.rankings} href="/rankings" />
          <SidebarNavItem icon={TrendingUp} label={t.sidebar.trends} href="/trends" />
          <SidebarNavItem icon={LineChart} label={t.sidebar.performance} href="/performance" />
          <SidebarNavItem icon={MessagesSquare} label={t.sidebar.assistant} href="/assistant" />
        </nav>

        <div className="flex flex-col gap-1 border-t border-border p-2.5">
          {collapsed ? (
            <>
              <div className="flex items-center justify-center gap-2 py-2 md:hidden">
                <ThemeToggle />
                <LanguageToggle />
              </div>
              <Tooltip label={t.sidebar.themeToggleAria}>
                <div className="hidden items-center justify-center px-3 py-2 md:flex">
                  <ThemeToggle />
                </div>
              </Tooltip>
            </>
          ) : (
            <div className="flex items-center justify-center gap-2 py-2">
              <ThemeToggle />
              <LanguageToggle />
            </div>
          )}
          <button
            type="button"
            onClick={toggle}
            aria-label={collapsed ? t.sidebar.expandAria : t.sidebar.collapseAria}
            className="hidden w-full items-center justify-center gap-2 rounded-lg px-3 py-2 text-sm text-muted hover:bg-card-elevated hover:text-fg md:flex"
          >
            {collapsed ? (
              <ChevronRight size={18} />
            ) : (
              <>
                <ChevronLeft size={18} />
                <span>{t.sidebar.collapse}</span>
              </>
            )}
          </button>
        </div>
      </aside>
    </>
  );
}
