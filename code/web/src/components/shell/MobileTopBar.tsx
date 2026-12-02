"use client";

import { Menu } from "lucide-react";

import { useNgonNgu } from "./LanguageContext";
import { Logo } from "./Logo";
import { useSidebar } from "./SidebarContext";

// Thanh trên cùng CHỈ hiện dưới md — thay cho rail Sidebar cố định (vốn chiếm 240px, không còn
// hiển thị dưới md, xem Sidebar.tsx) bằng một nút mở drawer. `sticky` để luôn thấy được lúc cuộn
// nội dung dài, cùng chiều cao cố định (h-14) để layout.tsx trừ đúng khoảng trống cho main.
export function MobileTopBar() {
  const { openMobile } = useSidebar();
  const { t } = useNgonNgu();

  return (
    <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between border-b border-border bg-sidebar-bg px-4 md:hidden">
      <Logo expanded />
      <button
        type="button"
        onClick={openMobile}
        aria-label={t.sidebar.openMenuAria}
        className="rounded-lg p-1.5 text-muted hover:bg-card-elevated hover:text-fg"
      >
        <Menu size={22} />
      </button>
    </header>
  );
}
