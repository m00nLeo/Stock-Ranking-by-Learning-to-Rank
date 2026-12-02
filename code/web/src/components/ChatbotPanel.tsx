"use client";

// Phần hiển thị chat (không có khung/viền riêng — khung bọc ngoài do nơi gọi quyết định: bong bóng
// nổi hay trang /assistant). Đọc/ghi lịch sử hội thoại từ `ChatWidgetContext` (CHUNG cho mọi nơi
// hiển thị) — mỗi lần gửi chỉ gửi ĐÚNG MỘT câu hỏi mới cho backend (`guiChatbot`), KHÔNG kèm theo
// các câu hỏi/trả lời trước đó. Backend xử lý độc lập từng câu theo đúng quy tắc đã chốt
// (dac_ta_he_thong_minh_hoa.md mục 9: cấm hội thoại nhiều lượt có bộ nhớ).
import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";

import {
  useChatWidget,
  type LuotHoiDap,
} from "@/components/chat/ChatWidgetContext";
import { useNgonNgu } from "@/components/shell/LanguageContext";
import { LogoMark } from "@/components/shell/Logo";

// Câu trả lời của chatbot (LLM) thường có định dạng Markdown (in đậm, danh sách...) — render đúng
// thành HTML thay vì hiện nguyên văn ký hiệu `**`/`-`. `remark-breaks` để xuống dòng đơn (không cần
// hai dấu xuống dòng liền) cũng tách dòng, vì câu trả lời model không phải lúc nào cũng tuân thủ
// chuẩn Markdown nghiêm ngặt (dòng trống giữa các đoạn).
const THANH_PHAN_MARKDOWN: Components = {
  p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
  strong: ({ children }) => (
    <strong className="font-semibold text-fg">{children}</strong>
  ),
  em: ({ children }) => <em className="italic">{children}</em>,
  ul: ({ children }) => (
    <ul className="mb-2 list-disc space-y-1 pl-5 last:mb-0">{children}</ul>
  ),
  ol: ({ children, start }) => (
    <ol start={start} className="mb-2 list-decimal space-y-1 pl-5 last:mb-0">
      {children}
    </ol>
  ),
  li: ({ children }) => <li>{children}</li>,
  h1: ({ children }) => (
    <p className="mb-1 font-semibold text-fg">{children}</p>
  ),
  h2: ({ children }) => (
    <p className="mb-1 font-semibold text-fg">{children}</p>
  ),
  h3: ({ children }) => (
    <p className="mb-1 font-semibold text-fg">{children}</p>
  ),
  a: ({ children, href }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="text-accent underline"
    >
      {children}
    </a>
  ),
  code: ({ children }) => (
    <code className="rounded bg-fg/10 px-1 py-0.5 text-xs">{children}</code>
  ),
};

// Model thường viết mọi mục lớn đều bắt đầu bằng "1." (dựa vào bộ render Markdown để tự đánh số),
// nhưng vì mỗi mục lớn lại kèm gạch đầu dòng con ngay sau — markdown coi đó là một danh sách có thứ
// tự MỚI mỗi lần, nên số luôn lặp lại "1." thay vì tăng dần. Đánh số lại các dòng bắt đầu bằng
// "số." ở đầu dòng (không thụt lề — phân biệt với gạch đầu dòng con thụt lề bên trong) thành một
// chuỗi tăng dần liên tục trước khi đưa cho ReactMarkdown.
function danhSoLaiMucLon(md: string): string {
  let dem = 0;
  return md
    .split("\n")
    .map((dong) => {
      const khop = dong.match(/^(\d+)\.(\s+)(.*)$/);
      if (!khop) return dong;
      dem += 1;
      return `${dem}.${khop[2]}${khop[3]}`;
    })
    .join("\n");
}

function NoiDungTraLoi({ noiDung }: { noiDung: string }) {
  const noiDungDaDanhSo = useMemo(() => danhSoLaiMucLon(noiDung), [noiDung]);
  return (
    <div className="text-sm leading-relaxed [&>*:last-child]:mb-0">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkBreaks]}
        components={THANH_PHAN_MARKDOWN}
      >
        {noiDungDaDanhSo}
      </ReactMarkdown>
    </div>
  );
}

function LuotChat({ luot }: { luot: LuotHoiDap }) {
  const { t } = useNgonNgu();
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col items-end gap-1">
        <span className="text-xs font-medium text-muted">{t.chatbot.you}</span>
        <div className="max-w-xl rounded-2xl rounded-br-sm bg-accent px-3 py-2 text-sm text-accent-fg">
          {luot.cau_hoi}
        </div>
      </div>
      <div className="flex items-start gap-2">
        <span className="mt-4 flex h-6 w-6 shrink-0 items-center justify-center">
          <LogoMark size={22} />
        </span>
        <div className="flex min-w-0 flex-col items-start gap-1">
          <span className="text-xs font-medium text-muted">
            {t.chatbot.assistantName}
          </span>
          <div className="max-w-xl rounded-2xl rounded-bl-sm bg-card-elevated px-3 py-2 text-fg">
            {luot.dang_cho ? (
              <span className="text-sm">{t.chatbot.typing}</span>
            ) : (
              <NoiDungTraLoi noiDung={luot.tra_loi ?? ""} />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export function ChatbotPanel({ rong = false }: { rong?: boolean }) {
  const { t } = useNgonNgu();
  const { lichSu, dangGui, gui } = useChatWidget();
  const [cau_hoi, setCauHoi] = useState("");
  const cuoiRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    requestAnimationFrame(() =>
      cuoiRef.current?.scrollIntoView({ behavior: "smooth" }),
    );
  }, [lichSu.length]);

  async function xuLyGui() {
    const noi_dung = cau_hoi;
    setCauHoi("");
    await gui(noi_dung);
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div
        className={"flex-1 space-y-4 overflow-y-auto " + (rong ? "p-6" : "p-4")}
      >
        {lichSu.length === 0 && (
          <div className="flex items-start gap-2">
            <LogoMark size={22} />
            <p className="rounded-2xl rounded-bl-sm bg-card-elevated px-3 py-2 text-sm text-muted">
              {t.chatbot.welcome}
            </p>
          </div>
        )}
        {lichSu.map((luot) => (
          <LuotChat key={luot.id} luot={luot} />
        ))}
        <div ref={cuoiRef} />
      </div>
      <form
        className={
          "flex gap-2 border-t border-border " + (rong ? "p-4" : "p-3")
        }
        onSubmit={(e) => {
          e.preventDefault();
          xuLyGui();
        }}
      >
        <input
          value={cau_hoi}
          onChange={(e) => setCauHoi(e.target.value)}
          placeholder={t.chatbot.inputPlaceholder}
          aria-label={t.chatbot.inputPlaceholder}
          className="flex-1 rounded-full border border-border bg-card px-4 py-2 text-sm text-fg outline-none focus:border-accent"
        />
        <button
          type="submit"
          disabled={dangGui || !cau_hoi.trim()}
          className="rounded-full bg-accent px-4 py-2 text-sm font-medium text-accent-fg disabled:opacity-50"
        >
          {t.chatbot.send}
        </button>
      </form>
    </div>
  );
}
