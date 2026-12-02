"use client";

// Chân trang: cảnh báo pháp lý (viết lại ngắn gọn, chuyên nghiệp — vẫn giữ đúng tinh thần "không
// phải khuyến nghị mua/bán/nắm giữ" theo dac_ta_he_thong_minh_hoa.md mục 5, chỉ đổi câu chữ cho một
// sản phẩm web độc lập, không còn nhắc "luận văn/nghiên cứu học thuật"). Không lấy nguyên văn
// `meta.canh_bao`/`meta.nguon_du_lieu` từ backend vì hai trường đó vẫn giữ văn phong học thuật cho
// luồng Gradio/chatbot gốc — chỉ dùng `tu_ngay`/`den_ngay` (dữ kiện thuần) từ /meta.
import { useEffect, useState } from "react";

import { layMeta } from "@/lib/api";
import { isLoi } from "@/lib/types";

import { useNgonNgu } from "./LanguageContext";

export function Footer() {
  const [denNgay, setDenNgay] = useState<string | null>(null);
  const [loi, setLoi] = useState<string | null>(null);
  const { t } = useNgonNgu();

  useEffect(() => {
    layMeta().then((r) => {
      if (isLoi(r)) setLoi(r.loi);
      else setDenNgay(r.den_ngay);
    });
  }, []);

  return (
    <footer className="border-t border-border px-6 py-3 text-xs text-muted">
      {loi ? (
        <span className="text-down">{t.footer.serverError(loi)}</span>
      ) : (
        <span>
          {t.footer.disclaimer}
          {denNgay && t.footer.dataAsOf(denNgay)}
        </span>
      )}
    </footer>
  );
}
