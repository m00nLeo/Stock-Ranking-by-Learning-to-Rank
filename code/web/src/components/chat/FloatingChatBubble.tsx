"use client";

import { MessageCircle, X } from "lucide-react";

import { useNgonNgu } from "@/components/shell/LanguageContext";

import { useChatWidget } from "./ChatWidgetContext";

export function FloatingChatBubble() {
  const { t } = useNgonNgu();
  const { isOpen, toggle } = useChatWidget();

  return (
    <button
      type="button"
      onClick={toggle}
      data-chat-toggle
      aria-label={isOpen ? t.chatbot.closeOpenAria : t.chatbot.openAria}
      className="fixed bottom-5 right-5 z-40 flex h-14 w-14 items-center justify-center rounded-full bg-accent text-accent-fg shadow-xl transition-transform hover:scale-105"
    >
      {isOpen ? <X size={24} /> : <MessageCircle size={24} />}
    </button>
  );
}
