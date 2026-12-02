"use client";

import { X } from "lucide-react";
import { useEffect, useRef } from "react";

import { ChatbotPanel } from "@/components/ChatbotPanel";
import { useNgonNgu } from "@/components/shell/LanguageContext";

import { useChatWidget } from "./ChatWidgetContext";

export function ChatWidgetPanel() {
  const { t } = useNgonNgu();
  const { isOpen, close } = useChatWidget();
  const panelRef = useRef<HTMLDivElement>(null);

  // Bấm ra ngoài khung chat (và không phải bong bóng kích hoạt, đã đánh dấu data-chat-toggle) thì
  // đóng lại — hành vi popover tiêu chuẩn, dù khung này không dùng Radix Popover (bong bóng nổi và
  // panel là hai phần tử fixed độc lập, không phải một cặp trigger/content của cùng một Popover).
  useEffect(() => {
    if (!isOpen) return;
    function xuLy(e: MouseEvent) {
      const target = e.target as HTMLElement;
      if (panelRef.current?.contains(target)) return;
      if (target.closest("[data-chat-toggle]")) return;
      close();
    }
    document.addEventListener("mousedown", xuLy);
    return () => document.removeEventListener("mousedown", xuLy);
  }, [isOpen, close]);

  if (!isOpen) return null;

  return (
    <div
      ref={panelRef}
      className="fixed bottom-24 right-5 z-40 flex h-[32rem] w-[24rem] max-w-[calc(100vw-2.5rem)] flex-col overflow-hidden rounded-2xl border border-border bg-card shadow-2xl"
    >
      <div className="flex items-center justify-between border-b border-border px-4 py-3">
        <div>
          <p className="text-sm font-semibold text-fg">{t.chatbot.panelTitle}</p>
          <p className="text-xs text-muted">{t.chatbot.panelSub}</p>
        </div>
        <button
          type="button"
          onClick={close}
          aria-label={t.chatbot.closeAria}
          className="rounded-md p-1.5 text-muted hover:bg-card-elevated hover:text-fg"
        >
          <X size={18} />
        </button>
      </div>
      <div className="min-h-0 flex-1">
        <ChatbotPanel />
      </div>
    </div>
  );
}
