"use client";

import type { ReactNode } from "react";

import { ChatWidgetPanel } from "@/components/chat/ChatWidgetPanel";
import { ChatWidgetProvider } from "@/components/chat/ChatWidgetContext";
import { FloatingChatBubble } from "@/components/chat/FloatingChatBubble";
import { LanguageProvider } from "@/components/shell/LanguageContext";
import { Footer } from "@/components/shell/Footer";
import { MobileTopBar } from "@/components/shell/MobileTopBar";
import { Sidebar } from "@/components/shell/Sidebar";
import { SidebarProvider } from "@/components/shell/SidebarContext";
import { TooltipProvider } from "@/components/shell/Tooltip";

export default function DashboardLayout({ children }: { children: ReactNode }) {
  return (
    <LanguageProvider>
      <SidebarProvider>
        <ChatWidgetProvider>
          <TooltipProvider>
            {/* Khung toàn màn hình, KHÔNG để trang tự cuộn — chỉ cột nội dung bên phải cuộn riêng.
                Tránh hẳn lớp "sidebar sticky trong flex cao hơn viewport" (hay bị lỗi để trống một
                khoảng khi nội dung dài hơn màn hình). */}
            <div className="flex h-screen overflow-hidden">
              <Sidebar />
              <div className="flex h-screen flex-1 flex-col overflow-y-auto">
                <MobileTopBar />
                <main className="flex-1 px-6 py-6">{children}</main>
                <Footer />
              </div>
            </div>
            <FloatingChatBubble />
            <ChatWidgetPanel />
          </TooltipProvider>
        </ChatWidgetProvider>
      </SidebarProvider>
    </LanguageProvider>
  );
}
