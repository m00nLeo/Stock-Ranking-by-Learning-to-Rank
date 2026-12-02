"use client";

import { ChatbotPanel } from "@/components/ChatbotPanel";
import { useNgonNgu } from "@/components/shell/LanguageContext";

export default function AssistantPage() {
  const { t } = useNgonNgu();
  return (
    <div className="flex h-[calc(100vh-8.5rem)] flex-col gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-fg">{t.assistantPage.title}</h1>
        <p className="text-sm text-muted">{t.assistantPage.subtitle}</p>
      </div>
      <div className="min-h-0 flex-1 rounded-xl border border-border bg-card">
        <ChatbotPanel rong />
      </div>
    </div>
  );
}
