"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { LucideIcon } from "lucide-react";

import { useSidebar } from "./SidebarContext";
import { Tooltip } from "./Tooltip";

type Props = {
  icon: LucideIcon;
  label: string;
  href?: string;
  onClick?: () => void;
  active?: boolean;
};

export function SidebarNavItem({ icon: Icon, label, href, onClick, active }: Props) {
  const { collapsed } = useSidebar();
  const pathname = usePathname();
  const dang_active = href ? pathname === href || pathname?.startsWith(href + "/") : !!active;

  // Thu gọn: ô icon vuông tỉ lệ 1:1 (h-10 w-10, không phụ thuộc padding ngang/dọc khác nhau như
  // trước — từng gây ô bị méo, không vuông). Mở rộng: giữ nguyên dạng pill ngang full width cũ.
  const noiDung = (
    <span
      className={
        "flex items-center gap-3 rounded-lg text-sm font-medium transition-colors " +
        (collapsed ? "h-10 w-10 justify-center " : "px-3 py-2.5 ") +
        (dang_active ? "bg-accent-soft text-accent-text" : "text-muted hover:bg-card-elevated hover:text-fg")
      }
    >
      <Icon size={20} strokeWidth={2} className="shrink-0" />
      {!collapsed && <span className="whitespace-nowrap">{label}</span>}
    </span>
  );

  return (
    <Tooltip label={label} disabled={!collapsed}>
      {href ? (
        <Link href={href} className={collapsed ? "flex justify-center" : "block"}>
          {noiDung}
        </Link>
      ) : (
        <button type="button" onClick={onClick} className={"text-left " + (collapsed ? "flex w-full justify-center" : "block w-full")}>
          {noiDung}
        </button>
      )}
    </Tooltip>
  );
}
