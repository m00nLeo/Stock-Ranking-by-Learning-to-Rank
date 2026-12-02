import type { NextConfig } from "next";

// Trang này không đọc dữ liệu phía server (không DB, không cookies/headers) — mọi dữ liệu lấy
// bằng fetch() từ trình duyệt tới backend FastAPI qua NEXT_PUBLIC_API_BASE_URL. Tắt Cache
// Components/Partial Prefetching (tính năng mới của Next.js 16, dành cho đọc dữ liệu phía server)
// vì không có lợi ích gì ở kiến trúc này, tránh ràng buộc prerender validation không cần thiết.
const nextConfig: NextConfig = {
  cacheComponents: false,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
