"use client";

// Công tắc sáng/tối kiểu neumorphism: núm tròn nổi (trắng, đổ bóng) trượt che một nửa khay, mỗi
// nửa khay có sẵn icon mặt trời/mặt trăng mờ — núm trượt tới đâu thì icon đậm bên trong núm thế
// chỗ icon mờ phía dưới tới đó. Dùng `transition` đặt thẳng qua inline style (ưu tiên cao nhất,
// không lệ thuộc thứ tự nạp CSS của Tailwind) để animation trượt luôn mượt, không bị ăn đè bởi quy
// tắc `transition` toàn cục ở globals.css.
import { Moon, Sun } from "lucide-react";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

import { useNgonNgu } from "@/components/shell/LanguageContext";

const RONG_KHAY = 64; // px (w-16)
const RONG_NUM = 32; // px (h-8 w-8)

export function ThemeToggle() {
  const { theme, setTheme, resolvedTheme } = useTheme();
  const { t } = useNgonNgu();
  const [mounted, setMounted] = useState(false);
  useEffect(() => {
    // Cờ "đã gắn vào DOM phía client" không suy được từ props/lượt render trước — đây là cách
    // next-themes khuyến nghị để tránh lệch nội dung HTML server/client lúc thuỷ hoá.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setMounted(true);
  }, []);

  if (!mounted) {
    return <div className="h-8 w-16 rounded-full border border-border" aria-hidden />;
  }

  const dang_toi = (theme === "system" ? resolvedTheme : theme) === "dark";

  return (
    <button
      type="button"
      onClick={() => setTheme(dang_toi ? "light" : "dark")}
      aria-label={t.sidebar.themeToggleAria}
      className="relative h-8 w-16 shrink-0 rounded-full bg-card-elevated"
    >
      <span className="absolute inset-0 flex items-center justify-between px-2.5">
        <Sun size={14} className="text-amber-500/50" />
        <Moon size={14} className="text-indigo-400/50" />
      </span>
      <span
        className="absolute top-0 flex h-8 w-8 items-center justify-center rounded-full bg-white shadow-[0_1px_3px_rgba(0,0,0,0.25),0_0_0_1px_rgba(0,0,0,0.04)]"
        style={{
          left: dang_toi ? RONG_KHAY - RONG_NUM : 0,
          transition: "left 320ms cubic-bezier(0.4, 0, 0.2, 1)",
        }}
      >
        {/* Hai icon LUÔN nằm sẵn trong DOM, chỉ đổi opacity/xoay — tránh việc React thay hẳn một
            component icon này bằng icon khác (gây hiện tượng "giật"/bật tắt tức thì ngay lúc núm bắt
            đầu trượt) thay vì chuyển mượt cùng lúc với animation trượt vị trí. */}
        <Sun
          size={16}
          className="absolute text-amber-500"
          style={{
            opacity: dang_toi ? 0 : 1,
            transform: dang_toi ? "rotate(90deg) scale(0.5)" : "rotate(0deg) scale(1)",
            transition: "opacity 320ms cubic-bezier(0.4, 0, 0.2, 1), transform 320ms cubic-bezier(0.4, 0, 0.2, 1)",
          }}
        />
        <Moon
          size={16}
          className="absolute text-indigo-500"
          style={{
            opacity: dang_toi ? 1 : 0,
            transform: dang_toi ? "rotate(0deg) scale(1)" : "rotate(-90deg) scale(0.5)",
            transition: "opacity 320ms cubic-bezier(0.4, 0, 0.2, 1), transform 320ms cubic-bezier(0.4, 0, 0.2, 1)",
          }}
        />
      </span>
    </button>
  );
}
