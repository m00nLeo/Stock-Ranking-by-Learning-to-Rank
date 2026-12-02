"use client";

// Công tắc chuyển ngôn ngữ (vi/en) — cùng phong cách neumorphism với ThemeToggle (khay + núm trượt),
// đặt cạnh nhau ở cuối sidebar. `transition` đặt qua inline style (không qua class Tailwind) vì cùng
// lý do đã ghi ở ThemeToggle: ưu tiên cao nhất, không bị quy tắc `transition` toàn cục ở globals.css
// ăn đè.
import { useNgonNgu } from "@/components/shell/LanguageContext";

const RONG_KHAY = 64; // px (w-16)
const RONG_NUM = 32; // px (h-8 w-8)

export function LanguageToggle() {
  const { ngonNgu, setNgonNgu, t } = useNgonNgu();
  const laTiengAnh = ngonNgu === "en";

  return (
    <button
      type="button"
      onClick={() => setNgonNgu(laTiengAnh ? "vi" : "en")}
      aria-label={t.sidebar.languageToggleAria}
      className="relative h-8 w-16 shrink-0 rounded-full bg-card-elevated"
    >
      <span className="absolute inset-0 flex items-center justify-between px-2 text-[10px] font-semibold text-muted/60">
        <span>VI</span>
        <span>EN</span>
      </span>
      <span
        className="absolute top-0 flex h-8 w-8 items-center justify-center rounded-full bg-white text-[10px] font-semibold text-accent shadow-[0_1px_3px_rgba(0,0,0,0.25),0_0_0_1px_rgba(0,0,0,0.04)]"
        style={{
          left: laTiengAnh ? RONG_KHAY - RONG_NUM : 0,
          transition: "left 320ms cubic-bezier(0.4, 0, 0.2, 1)",
        }}
      >
        {laTiengAnh ? "EN" : "VI"}
      </span>
    </button>
  );
}
